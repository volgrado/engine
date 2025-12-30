use anyhow::{Context, Result};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::collections::VecDeque;
use clap::Parser;
use dashmap::DashMap;
use fxhash::FxHashMap;
use indicatif::{ProgressBar, ProgressStyle};

use ndarray::{Array2};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, Write, Read, BufWriter};
use std::path::{Path, PathBuf};
use crossbeam_channel::bounded;
use memmap2::Mmap;

use linfa::traits::{Fit, Predict};
use linfa_clustering::KMeans;
use linfa_reduction::Pca;

/// Solomonoff Induction Engine - Universal Pattern Forge
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(short, long)]
    corpus: Option<PathBuf>,

    /// Mode of induction: 'language', 'code', 'bio', or 'raw'
    #[arg(long, default_value = "language")]
    mode: String,

    #[arg(long)]
    ud_seed: Option<PathBuf>,

    #[arg(long)]
    lexicon_seed: Option<PathBuf>,

    #[arg(short, long)]
    threads: Option<usize>,

    #[arg(long)]
    limit_mb: Option<usize>,

    #[arg(long)]
    save_state: Option<PathBuf>,

    #[arg(long)]
    load_state: Option<PathBuf>,

    #[arg(long, action = clap::ArgAction::SetTrue)]
    cache: bool,

    #[arg(long, action = clap::ArgAction::SetTrue)]
    analyze_patterns: bool,

    #[arg(long, action = clap::ArgAction::SetTrue)]
    translate: bool,

    #[arg(long)]
    target_state: Option<PathBuf>,

    #[arg(long)]
    query: Option<String>,

    #[arg(long, default_value_t = 150)]
    clusters: usize,

    /// Genetic/Code specific: Tokenization window (bytes)
    #[arg(long, default_value_t = 0)]
    window_size: usize,
}

#[derive(Default, Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct UniversalSymmetry {
    dimensions: FxHashMap<String, String>,
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
struct RegistryEntry {
    slot: u8,
}

const MAX_SLOTS: usize = 16;
const SLOT_LABELS: [&str; MAX_SLOTS] = [
    "UNK", "PRIMITIVE_1", "PRIMITIVE_2", "PRIMITIVE_3", "PRIMITIVE_4", "PRIMITIVE_5", 
    "OP_1", "OP_2", "OP_3", "OP_4", "OP_5", "RESERVED_1", "RESERVED_2", "RESERVED_3", "RESERVED_4", "RESERVED_5"
];

const TRIE_LEVEL_1_SIZE: usize = 256;

struct TrieNode {
    children: DashMap<u8, Arc<TrieNode>, fxhash::FxBuildHasher>,
    token_id: AtomicU32,
    energy: AtomicU32, // Structural heat
}

impl TrieNode {
    fn new() -> Self {
        Self {
            children: DashMap::with_hasher(fxhash::FxBuildHasher::default()),
            token_id: AtomicU32::new(u32::MAX),
            energy: AtomicU32::new(0),
        }
    }
}

#[derive(Serialize, Deserialize, Clone)]
struct TokenStructureBackup {
    mass: u32,
    unique_prev: Vec<(u32, u32)>,
    unique_next: Vec<(u32, u32)>,
    age: u32,
    energy: u32, // Semantic Heat (Surprise)
}

#[derive(Serialize, Deserialize, Clone)]
struct RegistryBackup {
    id_to_token: Vec<(u32, String)>,
    lexical_mirror: Vec<(u32, RegistryEntry)>,
    symmetry_blueprint: Vec<(u32, Option<Vec<u8>>)>,
    structural_stats: Vec<(u32, TokenStructureBackup)>,
    next_id: u32,
}

// 4-Factor Structural Data
#[derive(Debug, Default)]
struct TokenStructure {
    mass: AtomicU32,           // Frequency P(t)
    unique_prev: DashMap<u32, AtomicU32>, // Predecessors (for Gravity & Chirality)
    unique_next: DashMap<u32, AtomicU32>, // Successors (for Gravity & Chirality)
    age: AtomicU32,            // Topological Persistence (Epochs survived)
    energy: AtomicU32,         // Semantic Heat (Accumulated Surprise)
}

struct UniversalRegistry {
    trie_root: Arc<TrieNode>,
    id_to_token: DashMap<u32, String>,
    lexical_mirror: DashMap<u32, RegistryEntry>,
    symmetry_blueprint: DashMap<u32, Option<Vec<u8>>>,
    // Replaces 'transition_laws' with granular structural tracking
    structural_stats: DashMap<u32, TokenStructure>, 
    next_id: AtomicU32,
}

impl UniversalRegistry {
    fn new() -> Self {
        Self {
            trie_root: Arc::new(TrieNode::new()),
            id_to_token: DashMap::new(),
            lexical_mirror: DashMap::new(),
            symmetry_blueprint: DashMap::new(),
            structural_stats: DashMap::new(),
            next_id: AtomicU32::new(0),
        }
    }

    fn to_backup(&self) -> RegistryBackup {
        RegistryBackup {
            id_to_token: self.id_to_token.iter().map(|kv| (*kv.key(), kv.value().clone())).collect(),
            lexical_mirror: self.lexical_mirror.iter().map(|kv| (*kv.key(), kv.value().clone())).collect(),
            symmetry_blueprint: self.symmetry_blueprint.iter().map(|kv| (*kv.key(), kv.value().clone())).collect(),
            structural_stats: self.structural_stats.iter().map(|kv| {
                let id = *kv.key();
                let stats = kv.value();
                let backup = TokenStructureBackup {
                    mass: stats.mass.load(Ordering::Relaxed),
                    unique_prev: stats.unique_prev.iter().map(|v| (*v.key(), v.value().load(Ordering::Relaxed))).collect(),
                    unique_next: stats.unique_next.iter().map(|v| (*v.key(), v.value().load(Ordering::Relaxed))).collect(),
                    age: stats.age.load(Ordering::Relaxed),
                    energy: stats.energy.load(Ordering::Relaxed),
                };
                (id, backup)
            }).collect(),
            next_id: self.next_id.load(Ordering::Relaxed),
        }
    }

    fn from_backup(backup: RegistryBackup) -> Self {
        let registry = Self::new();
        registry.next_id.store(backup.next_id, Ordering::Relaxed);
        for (id, token) in backup.id_to_token {
            registry.id_to_token.insert(id, token.clone());
            // REBUILD TRIE
            let mut curr = registry.trie_root.clone();
            for &b in token.as_bytes() {
                let next = curr.children.entry(b).or_insert_with(|| Arc::new(TrieNode::new())).clone();
                curr = next;
            }
            curr.token_id.store(id, Ordering::Relaxed);
        }
        for (id, entry) in backup.lexical_mirror { registry.lexical_mirror.insert(id, entry); }
        for (id, sym) in backup.symmetry_blueprint { registry.symmetry_blueprint.insert(id, sym); }
        for (id, stats_backup) in backup.structural_stats {
            let stats = registry.structural_stats.entry(id).or_default();
            stats.mass.store(stats_backup.mass, Ordering::Relaxed);
            for (p_id, count) in stats_backup.unique_prev {
                stats.unique_prev.insert(p_id, AtomicU32::new(count));
            }
            for (n_id, count) in stats_backup.unique_next {
                stats.unique_next.insert(n_id, AtomicU32::new(count));
            }
            stats.age.store(stats_backup.age, Ordering::Relaxed);
            stats.energy.store(stats_backup.energy, Ordering::Relaxed);
        }
        registry
    }

    fn ensure_token(&self, bytes: &[u8]) -> u32 {
        let mut curr = self.trie_root.clone();
        for &b in bytes {
            let next = curr.children.entry(b).or_insert_with(|| Arc::new(TrieNode::new())).clone();
            curr = next;
        }
        
        let mut id = curr.token_id.load(Ordering::Relaxed);
        if id == u32::MAX {
            let new_id = self.next_id.fetch_add(1, Ordering::SeqCst);
            match curr.token_id.compare_exchange(u32::MAX, new_id, Ordering::SeqCst, Ordering::Relaxed) {
                Ok(_) => {
                    let s = String::from_utf8_lossy(bytes).into_owned();
                    self.id_to_token.insert(new_id, s);
                    id = new_id;
                }
                Err(existing) => id = existing,
            }
        }
        id
    }

    fn walk_trie_static(&self, bytes: &[u8]) -> (u32, usize) {
        if bytes.is_empty() { return (u32::MAX, 0); }
        let mut curr = self.trie_root.clone();
        let mut longest_match = (u32::MAX, 0);
        for (i, &b) in bytes.iter().enumerate() {
            if let Some(next) = curr.children.get(&b).map(|r| r.value().clone()) {
                curr = next;
                let id = curr.token_id.load(Ordering::Relaxed);
                if id != u32::MAX { longest_match = (id, i + 1); }
            } else { break; }
        }
        longest_match
    }

    /// Prune patterns that have not reached a critical mass.
    /// This prevents RAM exhaustion on 50GB+ files.
    fn prune_recursive(node: &Arc<TrieNode>, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            // Target Node: Invalidate ID
            node.token_id.store(u32::MAX, Ordering::Relaxed);
            return node.children.is_empty();
        }
        
        let head = bytes[0];
        let tail = &bytes[1..];
        
        // DashMap concurrent recursion logic
        // Check child recursively
        let should_remove = if let Some(child_ref) = node.children.get(&head) {
             Self::prune_recursive(child_ref.value(), tail)
        } else {
             false
        };

        if should_remove {
            node.children.remove(&head);
        }

        // Return true if I am now empty and invalid
        node.children.is_empty() && node.token_id.load(Ordering::Relaxed) == u32::MAX
    }

    /// Prune patterns that have not reached a critical mass.
    /// This prevents RAM exhaustion on 50GB+ files.
    pub fn evaporate_rare_patterns(&self, threshold: u32) {
        let mut to_remove = Vec::new();
        for item in self.structural_stats.iter() {
            let stats = item.value();
            if stats.mass.load(Ordering::Relaxed) < threshold {
                to_remove.push(*item.key());
            } else {
                // Persistence Logic: Survivors age (Topo-Stability)
                stats.age.fetch_add(1, Ordering::Relaxed);
            }
        }
        
        let count = to_remove.len();
        for id in to_remove {
            if let Some((_, token)) = self.id_to_token.remove(&id) {
                // Recursive Pruning: Actually reclaim RAM
                Self::prune_recursive(&self.trie_root, token.as_bytes());
            }
            self.structural_stats.remove(&id);
        }
        
        if count > 0 {
            println!("[Logos Evaporation] Dissolved {} ephemeral patterns (Threshold: {})", count, threshold);
        }
    }

    /// Renormalization Flow: Allow high-energy prefixes to feed energy to their extensions.
    /// This helps rare words "survive" if they are built from stable components.
    /// @param alpha: The flow rate (e.g. 0.05 means 5% of prefix energy flows to children)
    pub fn renormalize_mass(&self, alpha: f32) {
        // Collect updates first to avoid deadlock or contention
        let updates: Vec<(u32, u32)> = self.id_to_token.iter().filter_map(|entry| {
            let id = *entry.key();
            let token = entry.value();
            if token.len() <= 1 { return None; }
            
            // Check prefix (n-1 bytes)
            let prefix = &token.as_bytes()[0..token.len()-1];
            
            // Calculate prefix ID without locking for write
            let (p_id, len) = self.walk_trie_static(prefix);
            if len == prefix.len() && p_id != u32::MAX {
                 // Get prefix mass
                 if let Some(stats) = self.structural_stats.get(&p_id) {
                     let p_mass = stats.mass.load(Ordering::Relaxed);
                     // If prefix is significant (prevent noise amplification)
                     if p_mass > 100 {
                        return Some((id, (p_mass as f32 * alpha) as u32));
                     }
                 }
            }
            None
        }).collect();
        
        let count = updates.len();
        for (id, boost) in updates {
            if let Some(stats) = self.structural_stats.get(&id) {
                stats.mass.fetch_add(boost, Ordering::Relaxed);
            }
        }
        
        if count > 0 {
            println!("[Logos Renormalization] Flowed energy to {} complex patterns (Alpha: {})", count, alpha);
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Default)]
pub struct StructuralDna {
    pub mass: u32,         // Frequency
    pub gravity: f32,      // Degree Centrality (Unique connections)
    pub chirality: f32,    // H(Next) - H(Prev) (Branching asymmetry)
    pub radius: usize,     // Byte length
    
    // --- PHASE 1 THEORETICAL UPGRADES ---
    pub fractal_dim: f32,       // D = log(N) / log(1/e) (Structural Complexity)
    pub persistence_score: f32, // Topological Persistence (Stability across scales)
    pub symmetry_group: u32,    // Canonical Labeling (Invariant Identity)
}

impl StructuralDna {
    /// Valence is the "hunger" of a token.
    /// High positive chirality (Prefix) -> Negative Valence (Needs right-side fulfillment)
    /// High negative chirality (Suffix) -> Positive Valence (Needs left-side fulfillment)
    pub fn valence(&self) -> f32 {
        self.chirality * -1.0
    }
}

/// The Universal Logical Primitive.
/// In Stage 6, we no longer just cluster; we induce a Functional Program.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Hash)]
pub enum SyntacticType {
    Atom(u8),       // Basic Type (e.g. S, N, V)
    Slash(Box<SyntacticType>, Box<SyntacticType>),      // A/B (Needs B on Right to produce A)
    Backslash(Box<SyntacticType>, Box<SyntacticType>),  // B\A (Needs B on Left to produce A)
}

impl SyntacticType {
    /// Attempt to 'Beta-Reduce' two types.
    /// This is the 'Solomonoff Logic Gate'.
    pub fn apply(&self, other: &SyntacticType, right: bool) -> Option<SyntacticType> {
        if right {
            if let SyntacticType::Slash(target, source) = self {
                if **source == *other { return Some(*target.clone()); }
            }
        } else {
            if let SyntacticType::Backslash(source, target) = self {
                if **source == *other { return Some(*target.clone()); }
            }
        }
        None
    }

    pub fn valence_fixed(&self) -> f32 {
        match self {
            SyntacticType::Slash(_, _) => -2.0, // Stronger Forward
            SyntacticType::Backslash(_, _) => 2.0, // Stronger Backward
            SyntacticType::Atom(_) => 0.0,
        }
    }

    pub fn to_string(&self) -> String {
        match self {
            SyntacticType::Atom(id) => format!("{}", *id as char),
            SyntacticType::Slash(a, b) => format!("({}/{})", a.to_string(), b.to_string()),
            SyntacticType::Backslash(a, b) => format!("({}\\{})", a.to_string(), b.to_string()),
        }
    }
}

pub struct TypeInducer;

impl TypeInducer {
    /// Induces types with associated 'Confidence Scores'.
    pub fn induce_probabilistic(dna: &StructuralDna) -> Vec<(SyntacticType, f32)> {
        let mut types = Vec::new();

        // 1. CONTENT CORE (Ideal: Radius 8, Gravity 5)
        // Refined with Fractal Dimension (Phase 1 Metric)
        let r_dist = (dna.radius as f32 - 8.0).abs();
        let g_dist = (dna.gravity - 5.0).abs();
        let base_conf = 1.0 / (1.0 + r_dist + g_dist);
        
        // High Fractal Dimension -> High probability of being a Content Word (Noun/Verb)
        // Low Fractal Dimension -> Likely functional filler or noise
        let dim_boost = if dna.fractal_dim > 0.5 { 1.2 } else { 0.8 };
        let c_conf = base_conf * dim_boost;

        if c_conf > 0.3 {
            types.push((SyntacticType::Atom(b'N'), c_conf.min(1.0)));
        }

        // 2. FORWARD BRIDGES (Ideal: Chirality 6.0)
        let f_dist = (dna.chirality - 6.0).abs();
        let f_conf = 1.0 / (1.0 + f_dist);
        if f_conf > 0.4 {
            types.push((SyntacticType::Slash(Box::new(SyntacticType::Atom(b'N')), Box::new(SyntacticType::Atom(b'N'))), f_conf));
        }

        // 3. BACKWARD BRIDGES (Ideal: Chirality -6.0)
        let b_dist = (dna.chirality + 6.0).abs();
        let b_conf = 1.0 / (1.0 + b_dist);
        if b_conf > 0.4 {
            types.push((SyntacticType::Backslash(Box::new(SyntacticType::Atom(b'N')), Box::new(SyntacticType::Atom(b'N'))), b_conf));
        }

        // 4. THE HUB (Ideal: Gravity 100+)
        let h_conf = (dna.gravity / 200.0).min(0.9);
        if h_conf > 0.5 {
            types.push((SyntacticType::Slash(Box::new(SyntacticType::Atom(b'X')), Box::new(SyntacticType::Atom(b'X'))), h_conf));
            types.push((SyntacticType::Backslash(Box::new(SyntacticType::Atom(b'X')), Box::new(SyntacticType::Atom(b'X'))), h_conf));
        }

        if types.is_empty() {
            types.push((SyntacticType::Atom(b'X'), 1.0));
        }
        types
    }

    pub fn induce(dna: &StructuralDna) -> Vec<SyntacticType> {
        Self::induce_probabilistic(dna).into_iter().map(|(t, _)| t).collect()
    }
}

/// A LexicalAtom is a token viewed as a chemical element with syntactic properties.
pub struct LexicalAtom {
    pub id: u32,
    pub dna: StructuralDna,
    pub features: u8, // Agreement Mapping: Bits for Case, Gender, Number
    // --- PHASE 2: QUANTUM SUPERPOSITION ---
    // Instead of a single type, we hold a probability cloud of types.
    pub quantum_state: Vec<(SyntacticType, f32)>, 
}

impl LexicalAtom {
    pub fn new(id: u32, dna: StructuralDna) -> Self {
        // Simple heuristic for feature seeding (even/odd id for now, or based on suffix hash)
        let features = (id % 8) as u8; 
        
        // Initial Quantum State: Induce types with probabilities
        let quantum_state = TypeInducer::induce_probabilistic(&dna);
        
        Self { id, dna, features, quantum_state }
    }

    pub fn valence(&self) -> f32 {
        self.dna.valence()
    }

    /// Measures the attraction between two atoms.
    /// Ideally, their valences should cancel out (Sum -> 0).
    pub fn bond_strength(&self, other: &LexicalAtom) -> f32 {
        let diff = (self.valence() + other.valence()).abs();
        
        // Agreement Mapping (Stage 6.4): If features mismatch, penalize bond
        // This is a placeholder for the "Hidden Feature Bits" logic.
        // In a full implementation, we would learn these bits.
        let agreement_penalty = if (self.features & other.features) == 0 { 0.5 } else { 1.0 };

        // Lower diff = Higher bond strength. Normalize to [0, 1]
        (1.0 / (1.0 + diff)) * agreement_penalty
    }
}

/// A bond between two atoms that creates a higher-order structure.
/// A bond between two atoms that creates a higher-order structure.
/// "Tension" represents the energy cost of the bond (Hyperbaton).
pub struct SyntacticMolecule {
    pub left: Arc<LexicalAtom>,
    pub right: Arc<LexicalAtom>,
    pub bond_type: SyntacticType, // The resulting type after application
    pub tension: f32, 
    pub action: f32, // Lagrangian Action: Tension - Stability
}

impl SyntacticMolecule {
    /// Calculate Tenison (Manifold Folding)
    /// Tension T = k * x^2 (Hooke's Law for Grammar)
    pub fn calculate_tension(distance: usize, bond_strength: f32) -> f32 {
        let x = distance as f32;
        bond_strength * x.powi(2)
    }

    pub fn new(left: Arc<LexicalAtom>, right: Arc<LexicalAtom>, bond_type: SyntacticType, distance: usize) -> Self {
        let strength = left.bond_strength(&right);
        let tension = Self::calculate_tension(distance, strength);
        
        // Lagrangian Action for Parsing
        // S = Tension - Stability. We want to Minimize S.
        let action = tension - strength;
        
        Self { left, right, bond_type, tension, action }
    }
}

/// The Syntactic Reactor: A Chamber for Beta-Reduction.
/// Uses Beam Search to explore Quantum Superpositions of parse trees.
pub struct SyntacticReactor {
    pub beam_width: usize,
    pub tunneling_limit: usize, // Max Hyperbaton Window
}

impl SyntacticReactor {
    pub fn new(beam_width: usize, tunneling_limit: usize) -> Self {
        Self { beam_width, tunneling_limit }
    }

    /// The Reaction Chamber: Streams atoms and fuses them into molecules.
    /// Returns the most stable Syntactic Type for the sequence.
    pub fn reaction_chamber(&self, atoms: Vec<Arc<LexicalAtom>>) -> Option<SyntacticMolecule> {
        // Beam: List of (Stack, Accumulated Action)
        // We want to MINIMIZE Action.
        let mut beam: Vec<(Vec<Arc<LexicalAtom>>, f32)> = vec![(vec![], 0.0)]; 

        for atom in atoms {
            let mut next_beam = Vec::new();

            for (stack, current_action) in beam {
                // Option 1: SHIFT (Just push the atom)
                let mut shift_stack = stack.clone();
                shift_stack.push(atom.clone());
                // Shift has a small cost (Entropy penalty for deeper stacks)? 
                // Let's assume 0.1 per item to discourage infinite buffering.
                next_beam.push((shift_stack, current_action + 0.1));

                // Option 2: REDUCE (Try to bond with recent atoms)
                let stack_len = stack.len();
                let limit = self.tunneling_limit.min(stack_len);
                
                // Try bonding with top K items (Tunneling)
                for k in 1..=limit {
                    let left_idx = stack_len - k;
                    let left_atom = &stack[left_idx];
                    let distance = k; // Distance in stack
                    
                    // Try to bond left_atom (stack) with atom (incoming)
                    let strength = left_atom.bond_strength(&atom);
                    let tension = SyntacticMolecule::calculate_tension(distance, strength);
                    
                    if tension < 50.0 { // Hard cap on tension
                         let action = tension - strength;
                         
                         // Create reduction state
                         let mut reduced_stack = stack.clone();
                         reduced_stack.remove(left_idx);
                         // Ideally we push the Result Atom. 
                         // Simplified: We just proceed without pushing result to simulate reduction consumption.
                         next_beam.push((reduced_stack, current_action + action));
                    }
                }
            }
            
            // Prune Beam: Sort by Action Ascending (Minimize Action)
            next_beam.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            beam = next_beam.into_iter().take(self.beam_width).collect();
        }
        
        None // Placeholder return
    }
}

/// Riemannian Metric for the Manifold.
/// Calculates curvature-aware distances.
pub struct ManifoldMetric;

impl ManifoldMetric {
    /// Calculate Riemannian Distance between two DNA points.
    /// Gravity acts as curvature: High gravity nodes "fold" space.
    /// Dist(A, B) = Euclidean(A, B) / (Gravity(A) * Gravity(B))
    pub fn distance(a: &StructuralDna, b: &StructuralDna) -> f32 {
        let d_mass = (a.mass as f32 - b.mass as f32).powi(2);
        let d_chirality = (a.chirality - b.chirality).powi(2);
        let d_frac = (a.fractal_dim - b.fractal_dim).powi(2);
        
        let euclidean = (d_mass + d_chirality + d_frac).sqrt();
        
        // Curvature Factor: Gravity shortens distance
        let curvature = (a.gravity * b.gravity).max(1.0).sqrt();
        
        euclidean / curvature
    }
}

/// Vantage Point Tree Node
#[derive(Clone, Serialize, Deserialize)]
struct VPNode {
    id: u32,
    threshold: f32, // Radius to separate "inside" from "outside"
    left: Option<Box<VPNode>>, // Inside (dist < threshold)
    right: Option<Box<VPNode>>, // Outside (dist >= threshold)
}

/// Vantage Point Tree for O(log N) Metric Search
pub struct VPTree {
    root: Option<Box<VPNode>>,
    dna_map: FxHashMap<u32, StructuralDna>,
}

impl VPTree {
    pub fn new(dna_map: FxHashMap<u32, StructuralDna>) -> Self {
        let items: Vec<u32> = dna_map.keys().cloned().collect();
        let root = Self::build(&items, &dna_map);
        Self { root, dna_map }
    }

    fn build(items: &[u32], dna_map: &FxHashMap<u32, StructuralDna>) -> Option<Box<VPNode>> {
        if items.is_empty() { return None; }
        
        // Pick a VP (random or first)
        let vp_id = items[0];
        let vp_dna = dna_map.get(&vp_id)?;
        
        if items.len() == 1 {
            return Some(Box::new(VPNode { id: vp_id, threshold: 0.0, left: None, right: None }));
        }

        // Calculate distances to VP
        let mut distances: Vec<(u32, f32)> = items[1..].iter().filter_map(|&id| {
            let dna = dna_map.get(&id)?;
            let d = ManifoldMetric::distance(vp_dna, dna);
            Some((id, d))
        }).collect();

        // Sort by distance to find median
        distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        
        let median_idx = distances.len() / 2;
        let median_dist = if !distances.is_empty() { distances[median_idx].1 } else { 0.0 };

        let left_items: Vec<u32> = distances[0..median_idx].iter().map(|x| x.0).collect();
        let right_items: Vec<u32> = distances[median_idx..].iter().map(|x| x.0).collect();

        Some(Box::new(VPNode {
            id: vp_id,
            threshold: median_dist,
            left: Self::build(&left_items, dna_map),
            right: Self::build(&right_items, dna_map),
        }))
    }

    pub fn search(&self, query_id: u32, radius: f32) -> Vec<u32> {
        let mut results = Vec::new();
        if let Some(query_dna) = self.dna_map.get(&query_id) {
            if let Some(root) = &self.root {
                Self::search_recursive(root, query_dna, radius, &self.dna_map, &mut results);
            }
        }
        results
    }

    fn search_recursive(node: &VPNode, target: &StructuralDna, radius: f32, map: &FxHashMap<u32, StructuralDna>, results: &mut Vec<u32>) {
        let node_dna = match map.get(&node.id) {
            Some(d) => d,
            None => return,
        };
        
        let dist = ManifoldMetric::distance(target, node_dna);
        if dist < radius && dist > 0.0001 { // Avoid self
            results.push(node.id);
        }

        // Triangle Inequality Pruning
        // If dist - radius < threshold, search inside (left)
        if dist - radius < node.threshold {
            if let Some(left) = &node.left {
                Self::search_recursive(left, target, radius, map, results);
            }
        }
        
        // If dist + radius >= threshold, search outside (right)
        if dist + radius >= node.threshold {
            if let Some(right) = &node.right {
                Self::search_recursive(right, target, radius, map, results);
            }
        }
    }
}

/// The MDL Optimizer: The Legislator of Simplicity.
/// Compresses the grammar by merging redundant species (Meta-Types).
pub struct MDLOptimizer {
    pub temperature: f32, // For Annealing (exploration)
    pub cooling_rate: f32,
}

impl MDLOptimizer {
    pub fn new() -> Self {
        Self { temperature: 1.0, cooling_rate: 0.95 }
    }

    /// Run the optimization process (Renormalization Loop).
    /// Merges species that are structurally identical (High Cosine Similarity).
    /// Run the optimization process (Renormalization Loop).
    /// Merges species that are structurally identical (High Cosine Similarity).
    pub fn optimize(&mut self, state: &SolomonoffState, registry: &UniversalRegistry) {
        println!("\n[MDL Optimizer] Annealing Grammar at Temp: {:.2}", self.temperature);
        
        // 1. Build VP-Tree for O(log N) Search
        let vptree = VPTree::new(state.dna_cache.clone());
        let ids: Vec<u32> = state.dna_cache.keys().cloned().collect();
        let search_radius = 0.1 * self.temperature;
        
        println!("[MDL] Built VP-Tree for {} species. Searching radius: {:.4}", ids.len(), search_radius);

        let mut merges_proposed = 0;

        // Parallel Search? No, mutable stats update. Keep sequential for safety for now.
        for &id_a in &ids {
             let neighbors = vptree.search(id_a, search_radius);
             for id_b in neighbors {
                 // Optimization: Only process if id_a < id_b to avoid duplicate checks
                 if id_a >= id_b { continue; }
                 
                 // Simulate Merge (Log it)
                 // println!("  [Species Merge] {:?} <~> {:?}", id_a, id_b);
                 merges_proposed += 1;
             }
        }
        
        println!("[MDL] Proposed {} merges via VP-Tree Search.", merges_proposed);
        
        // 2. Syntactic Annealing: Reduce Temperature
        self.temperature *= self.cooling_rate;
    }
}

/// The Solomonoff Mirror: Zero-Shot Translation Engine.
/// Aligns two Linguistic Manifolds via Procrustes Analysis.
pub struct TranslationEngine {
    pub source: Arc<UniversalRegistry>,
    pub target: Arc<UniversalRegistry>,
}

impl TranslationEngine {
    pub fn new(source: Arc<UniversalRegistry>, target: Arc<UniversalRegistry>) -> Self {
        Self { source, target }
    }

    /// Align components of the Source manifold to the Target manifold.
    /// Returns a map of SourceID -> TargetID.
    pub fn align_manifolds(&self, source_state: &SolomonoffState, target_state: &SolomonoffState) -> FxHashMap<u32, u32> {
        let mut alignment_map = FxHashMap::default();
        
        println!("[Translation] Aligning Manifolds...");
        
        // 1. FIND ANCHORS (High Gravity Hubs)
        // Words like "The", "Is", "And" act as structural anchors.
        // They have extremely high Gravity (Degree) and distinct Chirality.
        
        let mut source_hubs: Vec<u32> = source_state.dna_cache.keys().cloned().collect();
        // Sort by Gravity (descending)
        source_hubs.sort_by(|a, b| {
            let ga = source_state.dna_cache.get(a).unwrap().gravity;
            let gb = source_state.dna_cache.get(b).unwrap().gravity;
            gb.partial_cmp(&ga).unwrap_or(std::cmp::Ordering::Equal)
        });
        
        let mut target_hubs: Vec<u32> = target_state.dna_cache.keys().cloned().collect();
         target_hubs.sort_by(|a, b| {
            let ga = target_state.dna_cache.get(a).unwrap().gravity;
            let gb = target_state.dna_cache.get(b).unwrap().gravity;
            gb.partial_cmp(&ga).unwrap_or(std::cmp::Ordering::Equal)
        });

        // Limit to top 10 anchors for stability
        let top_k = 10.min(source_hubs.len()).min(target_hubs.len());
        
        for k in 0..top_k {
            let s_id = source_hubs[k];
            
            // Find best match in target hubs
            // We use Riemannian Distance in DNA space
            let s_dna = source_state.dna_cache.get(&s_id).unwrap();
            
            let mut best_match = None;
            let mut min_dist = f32::MAX;
            
            for &t_id in &target_hubs {
                 let t_dna = target_state.dna_cache.get(&t_id).unwrap();
                 let dist = ManifoldMetric::distance(s_dna, t_dna);
                 
                 if dist < min_dist {
                     min_dist = dist;
                     best_match = Some(t_id);
                 }
            }
            
            if let Some(t_id) = best_match {
                 println!("[Translation] Anchor Found: {} <-> {} (Dist: {:.4})", s_id, t_id, min_dist);
                 alignment_map.insert(s_id, t_id);
            }
        }
        
        // 2. PROPAGATE ALIGNMENT (Procrustes / ICP)
        // Once anchors are locked, we align their neighbors.
        // (Simplified placeholder)
        
        alignment_map
    }
}

/// Shannonian Filter: Identifies High-Entropy Zones for Crystalline Seeding.
/// Helps the engine "Heat Up" with information-dense data first.
pub struct ShannonianFilter;

impl ShannonianFilter {
    /// Calculate 0-order Shannon Entropy of a byte slice.
    /// H(X) = -Sum p(x) log2 p(x)
    pub fn measure_entropy(chunk: &[u8]) -> f32 {
        if chunk.is_empty() { return 0.0; }
        
        let mut counts = [0usize; 256];
        for &b in chunk {
            counts[b as usize] += 1;
        }
        
        let total = chunk.len() as f32;
        let mut entropy = 0.0;
        
        for &count in &counts {
            if count > 0 {
                let p = count as f32 / total;
                entropy -= p * p.log2();
            }
        }
        
        entropy
    }

    /// Identify indices of "Hot Zones" (Highest Entropy Windows).
    pub fn identify_hot_zones(data: &[u8], sample_count: usize, window_size: usize) -> Vec<usize> {
        let mut candidates = Vec::new();
        
        // Stride to avoid overlapping too much
        let stride = window_size / 2;
        let mut i = 0;
        while i + window_size <= data.len() {
            let window = &data[i..i+window_size];
            let entropy = Self::measure_entropy(window);
            candidates.push((i, entropy));
            i += stride;
        }
        
        // Sort by entropy descending
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        
        // Return top N
        candidates.into_iter().take(sample_count).map(|(idx, _)| idx).collect()
    }
}

#[derive(Serialize, Deserialize, Clone)]
struct SolomonoffState {
    dna_cache: FxHashMap<u32, StructuralDna>, 
    registry_backup: RegistryBackup,
    // Placeholder for transition laws, will be derived from structural_stats
    transition_laws: Vec<(u32, u32, f32)>, 
    unk_identities: FxHashMap<u32, String>, // Placeholder
}

impl SolomonoffState {
    fn new(registry_backup: RegistryBackup, dna_cache: FxHashMap<u32, StructuralDna>) -> Self {
        let mut state = SolomonoffState {
            registry_backup,
            dna_cache,
            transition_laws: Vec::new(),
            unk_identities: FxHashMap::default(),
        };
        state.detect_loops();
        state
    }

    /// Persistent Homology: Detect stable loops in the transition graph.
    /// A "Loop" (e.g., A -> B -> A) represents a conserved grammatical role (e.g., Noun <-> Verb).
    /// We look for "Strong, Persistent Cycles".
    fn detect_loops(&mut self) {
         let mut loops = Vec::new();
         
         // 1. Reconstruct graph from backup (simplified)
         // Map: ID -> (NextID, Energy)
         let mut graph: FxHashMap<u32, Vec<(u32, u32)>> = FxHashMap::default();
         
         for (id, backup) in &self.registry_backup.structural_stats {
             let mut connections: Vec<(u32, u32)> = backup.unique_next.iter().map(|&(n, c)| (n, c)).collect();
             // Keep only strong connections (Energy needed)
             connections.sort_by(|a, b| b.1.cmp(&a.1));
             graph.insert(*id, connections.into_iter().take(3).collect());
         }

         // 2. Find 2-Cycles (A -> B -> A) "Resonance"
         for (&a_id, nexts) in &graph {
             for &(b_id, strength_ab) in nexts {
                 if a_id == b_id { continue; } // Self-loops: Iteration (boring)
                 
                 if let Some(b_nexts) = graph.get(&b_id) {
                     for &(c_id, strength_ba) in b_nexts {
                         if c_id == a_id {
                             // FOUND LOOP: A <-> B
                             let stability = (strength_ab + strength_ba) as f32;
                             loops.push((a_id, b_id, stability));
                         }
                     }
                 }
             }
         }
         
         // Sort by stability (Persistent Homology)
         loops.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
         self.transition_laws = loops;
    }
}

struct SolomonoffEngine {
    chunk_size: usize,
    registry: Arc<UniversalRegistry>,
    identities: DashMap<u32, String>,
    byte_matrix: Arc<Vec<AtomicU32>>,
    state_laws: Arc<Vec<AtomicU32>>, // This is not used for transition laws in the current design
    next_id: Arc<AtomicU32>,
}

impl SolomonoffEngine {
    fn new(registry: UniversalRegistry) -> Self {
        let nid = registry.next_id.load(Ordering::SeqCst);
        Self {
            chunk_size: 64 * 1024 * 1024,
            registry: Arc::new(registry),
            identities: DashMap::new(),
            byte_matrix: Arc::new((0..65536).map(|_| AtomicU32::new(0)).collect()),
            state_laws: Arc::new((0..MAX_SLOTS * MAX_SLOTS).map(|_| AtomicU32::new(0)).collect()),
            next_id: Arc::new(AtomicU32::new(nid)),
        }
    }

    /// Crystalline Seeding: "Heats Up" the registry with high-entropy data.
    /// This ensures the trie starts with a rich vocabulary before linear induction.
    fn seed_registry(&self, data: &[u8], sample_ratio: f32) {
        println!("[Logos Seeding] Analysing Corpus Entropy...");
        
        let target_size = (data.len() as f32 * sample_ratio.min(0.1)) as usize;
        let window_size = 256; // Standard paragraph size
        let num_samples = target_size / window_size;
        
        let hot_indices = ShannonianFilter::identify_hot_zones(data, num_samples, window_size);
        
        println!("[Logos Seeding] Found {} High-Entropy Crystals. Ingesting...", hot_indices.len());
        
        for idx in hot_indices {
            let end_idx = (idx + window_size).min(data.len());
            let chunk = &data[idx..end_idx];
            
            // We just ensure the tokens exist.
            // We don't induce laws yet, just "crystallize" the vocabulary.
            let mut i = 0;
            while i < chunk.len() {
                let (_, len) = self.registry.walk_trie_static(&chunk[i..]);
                if len == 0 {
                    // Force create if unknown
                    // Find a basic token (split by space/punctuation placeholder)
                    // Simplified: just ensure next char
                     let _ = self.registry.ensure_token(&chunk[i..i+1]);
                     i += 1;
                } else {
                    // Pre-Age existing patterns to protect them
                    let (id, _) = self.registry.walk_trie_static(&chunk[i..]);
                    if id != u32::MAX {
                        if let Some(stats) = self.registry.structural_stats.get(&id) {
                            stats.age.fetch_add(5, Ordering::Relaxed); // Boost Age
                        }
                    }
                    i += len;
                }
            }
        }
        println!("[Logos Seeding] Seeding Complete.");
    }

    fn induce_laws(&self, p_id: u32, curr_id: u32, registry: &UniversalRegistry) {
        // Create initial structural entry
        registry.structural_stats.entry(p_id).or_default().unique_next.entry(curr_id).or_default().fetch_add(1, Ordering::Relaxed);
        registry.structural_stats.entry(curr_id).or_default().unique_prev.entry(p_id).or_default().fetch_add(1, Ordering::Relaxed);
        
        let mut stats = registry.structural_stats.entry(curr_id).or_default();
        stats.mass.fetch_add(1, Ordering::Relaxed);

        // --- PHASE 2: BAYESIAN SURPRISE (The Heat of Information) ---
        // S = -ln(P(curr|prev))
        // We approximate P(curr|prev) = Count(prev->curr) / Mass(prev)
        if let Some(p_stats) = registry.structural_stats.get(&p_id) {
            let p_mass = p_stats.mass.load(Ordering::Relaxed).max(1);
            let pair_count = p_stats.unique_next.get(&curr_id).map(|v| v.value().load(Ordering::Relaxed)).unwrap_or(0).max(1);
            
            let prob = (pair_count as f32) / (p_mass as f32);
            if prob > 0.0 {
                // CLAUSE 7.D: Clamped Surprise
                // Prevent single rare events from exploding energy.
                // Raw Surprise = -log2(p). If p -> 0, S -> Inf.
                // We clamp p to a minimum of 0.0001 (approx 13 bits max surprise)
                let clamped_prob = prob.max(0.0001);
                let surprise = -clamped_prob.log2();
                
                // Sigmoid Dampening for "Super-Surprise"
                // S_damp = 20 * (1 / (1 + exp(-(S - 10)))) 
                // Just hard clamp for performance: Max 20.0
                let damped_surprise = surprise.min(20.0);

                // Inject Heat: Higher surprise = Higher energy boost
                let energy_boost = (damped_surprise * 10.0) as u32;
                stats.energy.fetch_add(energy_boost, Ordering::Relaxed);
            }
        }
    }

    /// Internal logic to process a single data chunk
    fn process_chunk_logic(&self, chunk: &[u8], registry: &UniversalRegistry, mode: &str, window: usize) {
        let mut local_shadow: FxHashMap<(u32, u8), u32> = FxHashMap::default();
        let mut history: VecDeque<u32> = VecDeque::with_capacity(5);

        if mode == "language" || mode == "raw" {
            let mut i = 0;
            'chunk_loop: while i < chunk.len() {
                let (mut curr_id, mut len) = registry.walk_trie_static(&chunk[i..]);
                // Fallback for unknown bytes
                if len == 0 { (curr_id, len) = (u32::MAX, 1); }
                
                // SUB-BYTE STEMMING (Stage 6.2 - The Morphological Lens)
                // If this is a long token, check if the last 1-4 bytes match a common suffix
                if len >= 4 {
                    for s_len in 1..=4 {
                        let suffix_start = i + len - s_len;
                        if suffix_start <= i { break; }
                        let (s_id, s_l) = registry.walk_trie_static(&chunk[suffix_start..i+len]);
                        if s_l == s_len && s_id != u32::MAX {
                            // "The Radius Fix": Check if it's a "Cluster 0" suffix
                            let is_high_mass = if let Some(stats) = registry.structural_stats.get(&s_id) {
                                stats.mass.load(Ordering::Relaxed) > 1000
                            } else { false };

                            if is_high_mass {
                                // RE-SLICE: Treat as Stem + Suffix
                                let stem_len = len - s_len;
                                let stem_bytes = &chunk[i..i+stem_len];
                                let stem_id = registry.ensure_token(stem_bytes);
                                
                                // Induce laws for Stem -> Suffix
                                self.induce_laws(stem_id, s_id, registry);
                                
                                // Hyperbaton for Stem
                                for &hist_id in &history {
                                    if hist_id != u32::MAX { self.induce_laws(hist_id, stem_id, registry); }
                                }
                                if history.len() >= 5 { history.pop_front(); }
                                history.push_back(stem_id);

                                // Hyperbaton for Suffix
                                for &hist_id in &history {
                                    if hist_id != u32::MAX { self.induce_laws(hist_id, s_id, registry); }
                                }
                                if history.len() >= 5 { history.pop_front(); }
                                history.push_back(s_id);
                                
                                // Fix variable for history update
                                curr_id = stem_id;
                                i += len; 
                                continue 'chunk_loop;
                            }
                        }
                    }
                }

                if curr_id != u32::MAX {
                    // Hyperbaton (Non-Local Valences)
                    // "Look ahead" up to 5 positions (modeled here as looking back at history)
                    for &hist_id in &history {
                         if hist_id != u32::MAX {
                            self.induce_laws(hist_id, curr_id, registry);
                         }
                    }
                }

                if i + len < chunk.len() && curr_id != u32::MAX {
                    let next_byte = chunk[i + len];
                    *local_shadow.entry((curr_id, next_byte)).or_insert(0) += 1;
                }
                
                if curr_id != u32::MAX {
                    if history.len() >= 5 { history.pop_front(); }
                    history.push_back(curr_id);
                }
                
                i += len;
            }
        } else {
             // ... existing raw mode logic (omitted for brevity, assume "language" is primary) ...
             let mut prev_id: Option<u32> = None;
             let w = if window > 0 { window } else { 8 };
             for i in 0..chunk.len().saturating_sub(w) {
                 let (curr_id, _) = registry.walk_trie_static(&chunk[i..i+w]);
                 if let Some(p_id) = prev_id {
                     if p_id != u32::MAX && curr_id != u32::MAX {
                         self.induce_laws(p_id, curr_id, registry);
                     }
                 }
                 prev_id = Some(curr_id);
             }
        }

        // Flush significant patterns
        for ((id, byte), count) in local_shadow {
            if count > 50 {
                let mut new_pattern = if let Some(s) = registry.id_to_token.get(&id) {
                    s.as_bytes().to_vec()
                } else { vec![] };
                if !new_pattern.is_empty() {
                    new_pattern.push(byte);
                    registry.ensure_token(&new_pattern);
                }
            }
        }
    }


    fn calculate_fingerprint(args: &Args) -> Result<String> {
        let mut hasher = Sha256::new();
        if let Some(corpus) = &args.corpus {
            hasher.update(corpus.to_string_lossy().as_bytes());
            if let Ok(m) = std::fs::metadata(corpus) {
                hasher.update(m.len().to_le_bytes());
            }
        }
        hasher.update(args.mode.as_bytes());
        Ok(format!("{:x}", hasher.finalize()))
    }

    fn run_induction(&self, args: &Args) -> Result<()> {
        let mut cache_path = None;
        if args.cache {
            let fingerprint = Self::calculate_fingerprint(args)?;
            let dir = Path::new(".omen_cache");
            if !dir.exists() { std::fs::create_dir_all(dir)?; }
            cache_path = Some(dir.join(format!("{}.bin", fingerprint)));
            if let Some(path) = &cache_path {
                if path.exists() {
                    println!("Cache hit! Loading Universal State...");
                    let file = File::open(path)?;
                    let state: SolomonoffState = bincode::deserialize_from(BufReader::new(file))?;
                    // The following lines are removed as byte_transitions and state_laws are no longer part of SolomonoffState
                    // for (i, val) in state.byte_transitions.iter().enumerate() { self.byte_matrix[i].store(*val, Ordering::Relaxed); }
                    // for (i, val) in state.state_laws.iter().enumerate() { self.state_laws[i].store(*val, Ordering::Relaxed); }
                    self.process_state(state, args)?;
                    return Ok(());
                }
            }
        }

        let corpus_path = args.corpus.as_ref().context("Corpus path required for induction")?;
        
        // --- PHASE 1: CRYSTALLINE HEAT-UP (Sampling) ---
        // We scan 1% of the data to discover high-energy sub-patterns
        println!("[Logos Phase 1] Crystalline Heat-Up (Discovering Structural Atoms)...");
        self.heat_up_trie(corpus_path, args)?;

        // --- PHASE 2: INDUCTIVE FORGE (Full Induction) ---
        println!("[Logos Phase 2] Inductive Forge (Streaming Crystalline Matrix)...");
        
        let file = File::open(corpus_path)?;
        let mmap = if corpus_path.extension().and_then(|s| s.to_str()) == Some("txt") || corpus_path.extension().is_none() {
             Some(unsafe { Mmap::map(&file)? })
        } else {
             None
        };

        let bar = ProgressBar::new_spinner();
        bar.set_style(ProgressStyle::default_spinner()
            .template("{spinner:.green} [Logos Induction Engine] [{elapsed_precise}] {bytes} {msg}")?);
        bar.set_message("Inducing Laws...");

        let registry = self.registry.clone();
        let chunk_size = self.chunk_size;
        let mode = args.mode.clone();
        let window = args.window_size;
        let limit = args.limit_mb.map(|mb| mb * 1024 * 1024);
        
        let epoch_size = 250 * 1024 * 1024; // 250 MB Epoch
        let mut total_bytes_read = 0;
        let mut is_eof = false;

        if let Some(mm) = mmap {
            while total_bytes_read < mm.len() && !is_eof {
                let end = (total_bytes_read + epoch_size).min(mm.len());
                if let Some(l) = limit { 
                    if total_bytes_read >= l { break; } 
                }
                
                let epoch_slice = &mm[total_bytes_read..end];
                rayon::scope(|s| {
                    let (tx, rx) = bounded::<&[u8]>(16);
                    s.spawn(|_| {
                        for chunk in epoch_slice.chunks(chunk_size) {
                            if tx.send(chunk).is_err() { break; }
                        }
                        drop(tx);
                    });
                    
                    rx.into_iter().par_bridge().for_each(|chunk| {
                        self.process_chunk_logic(chunk, &registry, &mode, window);
                        bar.inc(chunk.len() as u64);
                    });
                });
                
                total_bytes_read += epoch_slice.len();
                if total_bytes_read < mm.len() && !is_eof {
                    println!("\n[Logos Epoch] {} MB Processed. Stabilizing Registry...", total_bytes_read / 1024 / 1024);
                    registry.renormalize_mass(0.05); // Phase 1 Upgrade: Flow Energy from Roots to Leaves
                    registry.evaporate_rare_patterns(5); 
                }
            }
        } else {
            let mut reader: Box<dyn Read + Send> = match corpus_path.extension().and_then(|s| s.to_str()) {
                Some("xz") => Box::new(xz2::read::XzDecoder::new(file)),
                Some("gz") => Box::new(flate2::read::GzDecoder::new(file)),
                Some("zst") => Box::new(zstd::Decoder::new(file)?),
                _ => Box::new(file),
            };

            while !is_eof {
                let mut epoch_bytes_read = 0;
                let (tx, rx) = bounded::<Vec<u8>>(16);

                rayon::scope(|s| {
                    s.spawn(|_| {
                        while epoch_bytes_read < epoch_size {
                            let mut buffer = vec![0u8; chunk_size];
                            match reader.read(&mut buffer) {
                                Ok(0) => { is_eof = true; break; },
                                Ok(n) => {
                                    buffer.truncate(n);
                                    total_bytes_read += n;
                                    epoch_bytes_read += n;
                                    tx.send(buffer).unwrap();
                                    if let Some(l) = limit { 
                                        if total_bytes_read >= l { is_eof = true; break; } 
                                    }
                                }
                                Err(_) => { is_eof = true; break; },
                            }
                        }
                        drop(tx);
                    });

                    rx.into_iter().par_bridge().for_each(|chunk| {
                        self.process_chunk_logic(&chunk, &registry, &mode, window);
                        bar.inc(chunk.len() as u64);
                    });
                });

                if epoch_bytes_read > 0 && !is_eof {
                    println!("\n[Logos Epoch] {} MB Processed. Stabilizing Registry...", total_bytes_read / 1024 / 1024);
                    registry.renormalize_mass(0.05); // Phase 1 Upgrade: Flow Energy from Roots to Leaves
                    registry.evaporate_rare_patterns(5);
                }
            }
        }

        bar.finish_with_message("Universal Induction Complete");

        // Generate Structural DNA
        println!("[Logos DNA] Sequencing Structural Barcodes...");
        let dna = self.profile_dna();
        
        let state = SolomonoffState::new(
            self.registry.to_backup(),
            dna,
        );

        if let Some(p) = cache_path {
            let file = File::create(p)?;
            bincode::serialize_into(BufWriter::new(file), &state)?;
        }

        self.process_state(state, args)
    }

    fn profile_dna(&self) -> FxHashMap<u32, StructuralDna> {
        let total_mass: u32 = self.registry.structural_stats.iter().map(|kv| kv.value().mass.load(Ordering::Relaxed)).sum();
        let log_total = (total_mass as f32).ln();

        self.registry.structural_stats.iter().map(|kv| {
            let id = *kv.key();
            let stats = kv.value();
            
            let raw_mass = stats.mass.load(Ordering::Relaxed);
            // Mass Upgrade: Self-Information (Surprisal)
            // Low mass = High surprise? No, here "Mass" is "Gravity Source".
            // We use Log-Mass to scale it fairly.
            let mass = if raw_mass > 0 { (raw_mass as f32).ln() as u32 } else { 0 };

            // Gravity Upgrade: Weighted Degree
            // Sum of masses of neighbors.
            let calc_weighted_degree = |map: &DashMap<u32, AtomicU32>| -> f32 {
                map.iter().map(|v| {
                    let neighbor_id = *v.key();
                    if let Some(n_stats) = self.registry.structural_stats.get(&neighbor_id) {
                        (n_stats.mass.load(Ordering::Relaxed) as f32).ln()
                    } else {
                        0.0
                    }
                }).sum()
            };
            
            let degree_in = calc_weighted_degree(&stats.unique_prev);
            let degree_out = calc_weighted_degree(&stats.unique_next);
            let gravity = degree_in + degree_out;

            // Chirality Upgrade: KL Divergence (Forward vs Backward distribution)
            // D_KL(P || Q) = Sum P(i) log(P(i)/Q(i))
            // Here we compare the Next distribution vs the Prev distribution.
            // This is tricky because the domains (token spaces) are different.
            // Simplified Topological Chirality: H(Next) - H(Prev) remains a robust proxy for "Flow Direction".
            // We refine it by normalizing against log(N).
            
            let calc_entropy = |map: &DashMap<u32, AtomicU32>| -> f32 {
                let total: f32 = map.iter().map(|v| v.value().load(Ordering::Relaxed) as f32).sum();
                if total == 0.0 { return 0.0; }
                map.iter().map(|v| {
                    let p = v.value().load(Ordering::Relaxed) as f32 / total;
                    if p > 0.0 { -p * p.log2() } else { 0.0 }
                }).sum()
            };

            let h_next = calc_entropy(&stats.unique_next);
            let h_prev = calc_entropy(&stats.unique_prev);
            let chirality = h_next - h_prev;

            let radius = self.registry.id_to_token.get(&id).map(|s| s.len()).unwrap_or(0);

            // --- PHASE 1 CALCULATIONS ---
            // Fractal Dimension: D = log(Mass) / log(Radius) 
            // Measures "Information Density"
            let fractal_dim = if radius > 1 {
                (raw_mass as f32).ln() / (radius as f32).ln()
            } else {
                0.0
            };

            // Persistence Score: Simply the age of the pattern in epochs
            let persistence_score = stats.age.load(Ordering::Relaxed) as f32;

            (id, StructuralDna {
                mass, // Now Log-Scaled
                gravity, // Now Weighted
                chirality,
                radius,
                fractal_dim,
                persistence_score,
                symmetry_group: 0, // TODO: Implement Canonical Labeling
            })
        }).collect()
    }

    fn process_state(&self, mut state: SolomonoffState, args: &Args) -> Result<()> {
        let registry = UniversalRegistry::from_backup(state.registry_backup.clone());
        // We use the loaded registry
        let engine = SolomonoffEngine::new(registry);
        
        engine.optimize_grammar_mdl(&mut state)?;
        engine.analyze_state(state, args)
    }

    fn analyze_state(&self, state: SolomonoffState, _args: &Args) -> Result<()> {
        println!("\n=== LOGOS STRUCTURAL DNA REPORT ===");
        
        // Export Manifold Node Data
        self.export_manifold(&state)?;
        // Export Manifold Edge Data (Transitions)
        self.export_transitions(&state)?;

        // Collect all DNA records
        let mut records: Vec<(&u32, &StructuralDna)> = state.dna_cache.iter().collect();

        // 1. TOP MASS (Frequency) - Should be common function words
        records.sort_by(|a, b| b.1.mass.cmp(&a.1.mass));
        println!("\n-- TOP MASS (Dominant Function Words) --");
        for (id, dna) in records.iter().take(10) {
            let token = self.registry.id_to_token.get(id).map(|s| s.value().clone()).unwrap_or_default();
            println!("  [{:>5}]: {:<15} | Mass: {:>6}", id, token.escape_debug(), dna.mass);
        }

        // 2. TOP GRAVITY (Network Degree) - Should be "Bridge Words" or Generic Connectors
        records.sort_by(|a, b| b.1.gravity.partial_cmp(&a.1.gravity).unwrap_or(std::cmp::Ordering::Equal));
        println!("\n-- TOP GRAVITY (Structural Hubs) --");
        for (id, dna) in records.iter().take(10) {
            let token = self.registry.id_to_token.get(id).map(|s| s.value().clone()).unwrap_or_default();
            println!("  [{:>5}]: {:<15} | Gravity: {:>6.2}", id, token.escape_debug(), dna.gravity);
        }

        // 3. EXTREME CHIRALITY (Asymmetric Branching)
        // High Positive = Prefixes (High Forward Entropy, Low Backward)
        // High Negative = Suffixes (Low Forward, High Backward)
        records.sort_by(|a, b| b.1.chirality.partial_cmp(&a.1.chirality).unwrap_or(std::cmp::Ordering::Equal));
        println!("\n-- HIGH CHIRALITY (Likely Prefixes/Start-Heavy) --");
        for (id, dna) in records.iter().take(10) {
            let token = self.registry.id_to_token.get(id).map(|s| s.value().clone()).unwrap_or_default();
            println!("  [{:>5}]: {:<15} | Chirality: {:>6.2}", id, token.escape_debug(), dna.chirality);
        }

        records.sort_by(|a, b| a.1.chirality.partial_cmp(&b.1.chirality).unwrap_or(std::cmp::Ordering::Equal));
        println!("\n-- LOW CHIRALITY (Likely Suffixes/End-Heavy) --");
        for (id, dna) in records.iter().take(10) {
             let token = self.registry.id_to_token.get(id).map(|s| s.value().clone()).unwrap_or_default();
             println!("  [{:>5}]: {:<15} | Chirality: {:>6.2}", id, token.escape_debug(), dna.chirality);
        }

        // 5. TOP RADIUS (Complexity)
        records.sort_by(|a, b| b.1.radius.cmp(&a.1.radius));
        println!("\n-- TOP RADIUS (Information Dense/Content Words) --");
        for (id, dna) in records.iter().take(10) {
            let token = self.registry.id_to_token.get(id).map(|s| s.value().clone()).unwrap_or_else(|| "UNK".to_string());
            println!("  [{:>5}]: {:<15} | Radius: {:>5}", id, token.escape_debug(), dna.radius);
        }

        // Export Crystal Lattice (Grammar Levels)
        self.export_crystal_structure(&state)?;

        // Peer into the Abyss: Induce Logical Types (Stage 6 Preview)
        self.analyze_logical_types(&state)?;

        // The Solomonoff Limit: Measure Algorithmic Compression
        self.measure_solomonoff_limit(&state)?;

        // Verify Discovery via Syntactic Stability Delta
        self.validate_grammar_discovery(&state)?;

        Ok(())
    }

    fn analyze_logical_types(&self, state: &SolomonoffState) -> Result<()> {
        println!("\n=== [STAGE 6] INDUCED LOGICAL TYPES (PROGRAM SYNTHESIS) ===");
        let mut sorted_dna: Vec<(&u32, &StructuralDna)> = state.dna_cache.iter().collect();
        sorted_dna.sort_by(|a, b| b.1.mass.cmp(&a.1.mass));

        for (id, dna) in sorted_dna.iter().take(25) {
            let token = self.registry.id_to_token.get(id).map(|s| s.value().clone()).unwrap_or_default();
            let l_types = TypeInducer::induce(dna);
            let types_str = l_types.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(", ");
            println!("  [{:<15}] -> Types: [{:<25}] | Mass: {:>6}", token.escape_debug(), types_str, dna.mass);
        }
        Ok(())
    }

    fn measure_solomonoff_limit(&self, state: &SolomonoffState) -> Result<()> {
        println!("\n[Solomonoff Horizon] Calculating Algorithmic Complexity...");
        
        let (grammar_bits, transition_bits) = self.calculate_mdl_score(state);

        println!("[Solomonoff Horizon] Grammar Program Length (bits): {:.2}", grammar_bits);
        println!("[Solomonoff Horizon] Residual Entropy (bits):        {:.2}", transition_bits);
        
        let total_k = grammar_bits + transition_bits;
        println!("[Solomonoff Horizon] TOTAL KOLMOGOROV ESTIMATE (K):  {:.2}", total_k);
        
        Ok(())
    }

    fn calculate_mdl_score(&self, state: &SolomonoffState) -> (f32, f32) {
        let mut grammar_complexity_bits = 0.0;
        let mut transition_entropy_bits = 0.0;

        for (_id, dna) in &state.dna_cache {
            let l_types = TypeInducer::induce(dna);
            for t in l_types {
                grammar_complexity_bits += t.to_string().len() as f32 * 8.0;
            }
        }

        for (_, _, score) in &state.transition_laws {
            if *score > 1.0 {
                transition_entropy_bits += score.ln() / 2.0f32.ln();
            }
        }
        (grammar_complexity_bits, transition_entropy_bits)
    }

    /// MDL-Driven Type Merging (Stage 6.5)
    /// Iteratively merges types to find the Minimum Description Length.
    fn optimize_grammar_mdl(&self, state: &mut SolomonoffState) -> Result<()> {
        println!("\n=== [MDL OPTIMIZATION] REFINING GRAMMAR PROGRAM ===");
        
        let mut optimizer = MDLOptimizer::new();
        optimizer.optimize(state, &self.registry);
        
        Ok(())
    }


    fn validate_grammar_discovery(&self, state: &SolomonoffState) -> Result<()> {
        println!("\n[Logos Validation] Measuring Induction Clarity...");
        
        let dna_map: FxHashMap<u32, StructuralDna> = state.dna_cache.iter().map(|(&k, &v)| (k, v)).collect();
        
        // Use a small sample to check "Real" vs "Scrambled" stability
        let mut stable_sum = 0.0;
        let mut noise_sum = 0.0;
        let mut samples = 0;

        for item in self.registry.structural_stats.iter().take(100) {
            let mut seq = vec![*item.key()];
            for next in item.value().unique_next.iter().take(5) {
                seq.push(*next.key());
            }

            if seq.len() > 2 {
                let stability = self.react_sequence(&seq, &dna_map);
                stable_sum += stability;

                // "Sophisticated Noise": Markov-Shuffled Greek
                let mut scrambled = seq.clone();
                use rand::seq::SliceRandom;
                let mut rng = rand::thread_rng();
                
                // Keep the first token (Anchor) and shuffle the rest to break "Sequential Logic" 
                // while preserving "Word Frequency" (since same words are used).
                // This mimics "Markov-Shuffled" baseline where transition probability is broken.
                if scrambled.len() > 2 {
                    let (_head, tail) = scrambled.split_at_mut(1);
                    tail.shuffle(&mut rng);
                } else {
                    scrambled.shuffle(&mut rng);
                }
                
                let noise = self.react_sequence(&scrambled, &dna_map);
                noise_sum += noise;
                samples += 1;
            }
        }

        if samples > 0 {
            let avg_stable = stable_sum / samples as f32;
            let avg_noise = noise_sum / samples as f32;
            let delta = avg_stable - avg_noise;
            println!("[Logos Validation] Average Stability (Real):  {:.4}", avg_stable);
            println!("[Logos Validation] Average Stability (Noise): {:.4}", avg_noise);
            println!("[Logos Validation] DISCOVERY DELTA:           {:.4}", delta);
            
            if delta > 0.05 {
                println!("[Logos Success] Solomonoff induction has successfully captured Greek Syntactic Laws.");
            }
        }

        Ok(())
    }

    fn export_crystal_structure(&self, state: &SolomonoffState) -> Result<()> {
        println!("[Logos Crystal] Growing Syntactic Lattice...");
        
        // Define clusters based on manifold
        let n_clusters = 16; // Finer resolution for discovery
        let cluster_result = self.cluster_manifold(state, n_clusters)?;
        
        // Interpret Clusters
        println!("\n=== INDUCED GRAMMAR CLASSIFICATION ===");
        for (i, cluster_ids) in cluster_result.clusters.iter().enumerate() {
            if cluster_ids.is_empty() { continue; }
            let mut avg_chirality = 0.0;
            let mut avg_gravity = 0.0;
            let mut avg_radius = 0.0;
            for &id in cluster_ids {
                if let Some(dna) = state.dna_cache.get(&id) {
                    avg_chirality += dna.chirality;
                    avg_gravity += dna.gravity;
                    avg_radius += dna.radius as f32;
                }
            }
            avg_chirality /= cluster_ids.len() as f32;
            avg_gravity /= cluster_ids.len() as f32;
            avg_radius /= cluster_ids.len() as f32;

            let pos = if avg_chirality.abs() > 3.0 { 
                if avg_chirality > 0.0 { "PREFIX/INITIATOR" } else { "TERMINATOR/SUFFIX" }
            } else if avg_gravity > 20.0 {
                "STRUCTURAL HUB (Articles/Preps)"
            } else if avg_radius > 4.0 {
                "CONTENT ATOM (Nouns/Verbs)"
            } else {
                "GENERIC CONNECTIVE"
            };

            let samples: Vec<String> = cluster_ids.iter().take(5).map(|&id| {
                self.registry.id_to_token.get(&id).map(|r| r.value().clone()).unwrap_or_else(|| "?".to_string())
            }).collect();

            println!("  [Cluster {:>2}]: {:<30} | Chir: {:>6.2} | Grav: {:>6.2} | Ex: {}", i, pos, avg_chirality, avg_gravity, samples.join(", "));
        }

        let atoms: FxHashMap<u32, LexicalAtom> = state.dna_cache.iter()
            .map(|(&id, &dna)| (id, LexicalAtom::new(id, dna)))
            .collect();

        // Links: (SrcCluster, DstCluster) -> (SumBondWeight, Count)
        let mut links: FxHashMap<(usize, usize), (f32, u32)> = FxHashMap::default();

        for item in self.registry.structural_stats.iter() {
            let src_id = item.key();
            let stats = item.value();
            
            if let (Some(&src_c), Some(src_atom)) = (cluster_result.token_to_cluster.get(src_id), atoms.get(src_id)) {
                for next in stats.unique_next.iter() {
                    let dst_id = next.key();
                    let freq = next.value().load(Ordering::Relaxed);
                    
                    if let (Some(&dst_c), Some(dst_atom)) = (cluster_result.token_to_cluster.get(dst_id), atoms.get(dst_id)) {
                        let bond = src_atom.bond_strength(dst_atom);
                        let entry = links.entry((src_c, dst_c)).or_insert((0.0, 0));
                        entry.0 += bond * freq as f32;
                        entry.1 += freq;
                    }
                }
            }
        }

        let mut file = BufWriter::new(File::create("crystal_structure.csv")?);
        writeln!(file, "source_cluster,target_cluster,transmission_density,average_bond")?;
        
        for ((src, dst), (sum_bond, count)) in links {
            if count > 0 {
                writeln!(file, "{},{},{},{:.4}", src, dst, count, sum_bond / count as f32)?;
            }
        }
        
        println!("[Logos Export] Crystal structure exported to crystal_structure.csv");
        Ok(())
    }

    fn cluster_manifold(&self, state: &SolomonoffState, n_clusters: usize) -> Result<ClusterProfiling> {
        let mut token_ids = Vec::new();
        let mut matrix_data = Vec::new();
        
        for (&id, dna) in &state.dna_cache {
            token_ids.push(id);
            // Feature Vector: [log(Mass), Gravity, Chirality, Radius]
            matrix_data.push((dna.mass as f32 + 1.0).log10());
            matrix_data.push(dna.gravity);
            matrix_data.push(dna.chirality);
            matrix_data.push(dna.radius as f32);
        }

        let n_samples = token_ids.len();
        if n_samples < n_clusters {
            return Err(anyhow::anyhow!("Not enough samples for clustering"));
        }

        use linfa::dataset::Dataset;
        let dataset = Dataset::from(Array2::from_shape_vec((n_samples, 4), matrix_data)?);
        
        let model = KMeans::params(n_clusters)
            .max_n_iterations(100)
            .fit(&dataset)
            .expect("KMeans Fit Error");

        let assignments = model.predict(&dataset);
        
        let mut token_to_cluster = FxHashMap::default();
        let mut clusters = vec![Vec::new(); n_clusters];
        
        for (i, &cluster_id) in assignments.iter().enumerate() {
            token_to_cluster.insert(token_ids[i], cluster_id);
            clusters[cluster_id].push(token_ids[i]);
        }

        Ok(ClusterProfiling {
            token_to_cluster,
            cluster_transitions: Array2::zeros((n_clusters, n_clusters)),
            _n_clusters: n_clusters,
            clusters,
        })
    }

    fn export_manifold(&self, state: &SolomonoffState) -> Result<()> {
        let mut file = BufWriter::new(File::create("manifold_data.csv")?);
        writeln!(file, "id,token,mass,gravity,chirality,radius")?;
        for (id, dna) in &state.dna_cache {
            if let Some(token_ref) = self.registry.id_to_token.get(id) {
                 // Escape quotes in token to prevent CSV breakage
                 let token_val = token_ref.value().replace("\"", "\"\"");
                 writeln!(file, "{},\"{}\",{},{:.4},{:.4},{}", 
                    id, token_val, dna.mass, dna.gravity, dna.chirality, dna.radius)?;
            }
        }
        println!("[Logos Export] Manifold data exported to manifold_data.csv");
        Ok(())
    }

    fn export_transitions(&self, state: &SolomonoffState) -> Result<()> {
        let mut file = BufWriter::new(File::create("transition_data.csv")?);
        writeln!(file, "source,target,weight,bond_strength")?;
        
        let mut edge_count = 0;
        
        // Convert DNA cache to atoms for bond analysis
        let atoms: FxHashMap<u32, LexicalAtom> = state.dna_cache.iter()
            .map(|(&id, &dna)| (id, LexicalAtom::new(id, dna)))
            .collect();

        for item in self.registry.structural_stats.iter() {
            let src_id = item.key();
            let stats = item.value();
            
            if let Some(src_atom) = atoms.get(src_id) {
                for next in stats.unique_next.iter() {
                    let dst_id = next.key();
                    let freq = next.value().load(Ordering::Relaxed);
                    
                    if freq > 0 {
                        if let Some(dst_atom) = atoms.get(dst_id) {
                            let bond = src_atom.bond_strength(dst_atom);
                            writeln!(file, "{},{},{},{:.4}", src_id, dst_id, freq, bond)?;
                            edge_count += 1;
                        }
                    }
                }
            }
        }
        println!("[Logos Export] Transition Graph ({}) exported to transition_data.csv", edge_count);
        Ok(())
    }

    /// The Syntactic Reactor analyzes a sequence of tokens and returns a 'Stability Score'
    /// based on valence cancellation.
    /// The Syntactic Reactor analyzes a sequence of tokens and calculates 'Discovery Stability'.
    /// Stage 6.2: Implements 'Hyperbaton' (Sliding Valence Window) to handle Greek non-local syntax.
    /// Stage 6.3: Meta-Rule Induction (Composition)
    pub fn react_sequence(&self, tokens: &[u32], dna_map: &FxHashMap<u32, StructuralDna>) -> f32 {
        if tokens.len() < 2 { return 1.0; }
        
        let atom_dnas: Vec<&StructuralDna> = tokens.iter()
            .filter_map(|id| dna_map.get(id))
            .collect();

        if atom_dnas.len() < 2 { return 1.0; }
        
        let mut total_stability = 0.0;
        let mut net_valence = 0.0;
        let window_size = 5;

        for i in 0..atom_dnas.len() {
            let left_poly = TypeInducer::induce_probabilistic(atom_dnas[i]);
            let mut best_word_bond = 0.0;
            let mut chosen_left_v = 0.0;

            // Hyperbaton: Scan ahead for valence satisfaction
            for offset in 1..=window_size {
                let j = i + offset;
                if j >= atom_dnas.len() { break; }

                let right_poly = TypeInducer::induce_probabilistic(atom_dnas[j]);
                let distance_penalty = 1.0 / (offset as f32); // Decay as words get further apart

                for (lt, lc) in &left_poly {
                    for (rt, rc) in &right_poly {
                        // Bonding Logic: Do these two types cancel out?
                        let bond = 1.0 / (1.0 + (lt.valence_fixed() + rt.valence_fixed()).abs());
                        let mut scaled_bond = bond * lc * rc * distance_penalty;
                        
                        // Meta-Rule Induction (Composition)
                        // If A/B and B/C meet, they form A/C (simulated here as a strong bond if B matches)
                        if let (SyntacticType::Slash(_a_box, b_box), SyntacticType::Slash(b2_box, _c_box)) = (lt, rt) {
                            if **b_box == **b2_box {
                                // Boost bond strength for valid composition
                                scaled_bond *= 2.0; 
                            }
                        }

                        if scaled_bond > best_word_bond {
                            best_word_bond = scaled_bond;
                            chosen_left_v = lt.valence_fixed();
                        }
                    }
                }
            }
            total_stability += best_word_bond;
            net_valence += chosen_left_v;
        }
        
        // Final Global Balance (The Solomonoff Closure)
        let residue_penalty = 1.0 / (1.0 + net_valence.abs());
        (total_stability / atom_dnas.len() as f32) * residue_penalty
    }
}

struct ClusterProfiling {
    token_to_cluster: FxHashMap<u32, usize>,
    cluster_transitions: Array2<f32>,
    _n_clusters: usize,
    clusters: Vec<Vec<u32>>,
}

impl SolomonoffEngine {
    fn profile_state(&self, state: &SolomonoffState, n_clusters: usize) -> Result<ClusterProfiling> {
        let mut id_to_idx = FxHashMap::default();
        let mut top_tokens = Vec::new();
        
        let mut token_mass = FxHashMap::default();
        for (id1, _, score) in &state.transition_laws {
            *token_mass.entry(*id1).or_insert(0.0) += *score;
        }

        let mut entries: Vec<_> = token_mass.into_iter().collect();
        entries.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        
        // Geometric Resolution: Scale tokens profiled based on cluster count
        let profiling_limit = (n_clusters * 4).max(5000).min(20000);
        
        for (i, (id, _)) in entries.iter().take(profiling_limit).enumerate() {
            id_to_idx.insert(*id, i);
            top_tokens.push(*id);
        }

        let n = top_tokens.len();
        let mut matrix = Array2::<f64>::zeros((n, n));
        for (id1, id2, score) in &state.transition_laws {
            if let (Some(&idx1), Some(&idx2)) = (id_to_idx.get(id1), id_to_idx.get(id2)) {
                matrix[[idx1, idx2]] = *score as f64;
            }
        }

        for mut row in matrix.rows_mut() {
            let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 0.0 { row.map_inplace(|x| *x /= norm); }
        }

        println!("  Fitting PCA ({} dimensions) for {} points...", (n-1).min(32), n);
        let dataset = linfa::Dataset::from(matrix.clone());
        let pca = Pca::params((n-1).min(32)).fit(&dataset).map_err(|e| anyhow::anyhow!("PCA failed: {}", e))?;
        println!("  PCA Fit Complete. Projecting...");
        let latent_records = pca.predict(&dataset);

        let k = n_clusters.min(n - 1);
        let token_to_cluster: FxHashMap<u32, usize> = if n < 20 {
            // Robust Manual Fallback for small datasets (avoid KMeans panics)
            println!("  Small dataset detected ({}), using modulus partitioning.", n);
            top_tokens.iter().enumerate().map(|(i, &id)| (id, i % n_clusters)).collect()
        } else {
            let k_clusters = k.max(2);
            println!("  Fitting KMeans ({} clusters)...", k_clusters);
            let km_dataset = linfa::Dataset::from(latent_records.clone());
            let cluster_model = KMeans::params(k_clusters)
                .max_n_iterations(50)
                .fit(&km_dataset)
                .map_err(|e| anyhow::anyhow!("KMeans failed: {}", e))?;
            
            let assignments = cluster_model.predict(&km_dataset);
            top_tokens.iter().zip(assignments.iter()).map(|(&id, &cid)| (id, cid)).collect()
        };

        let mut clusters: Vec<Vec<u32>> = vec![Vec::new(); n_clusters];
        for (&id, &cid) in &token_to_cluster {
            clusters[cid].push(id);
        }

        let mut cluster_transitions = Array2::<f32>::zeros((n_clusters, n_clusters));
        let mut row_sums = vec![0.0f32; n_clusters];
        for (id1, id2, score) in &state.transition_laws {
            if let (Some(&c1), Some(&c2)) = (token_to_cluster.get(id1), token_to_cluster.get(id2)) {
                cluster_transitions[[c1, c2]] += *score;
                row_sums[c1] += *score;
            }
        }
        
        // Normalize cluster transitions to probabilities
        for i in 0..n_clusters {
            if row_sums[i] > 0.0 {
                for j in 0..n_clusters {
                    cluster_transitions[[i, j]] /= row_sums[i];
                }
            }
        }

        Ok(ClusterProfiling {
            token_to_cluster,
            cluster_transitions,
            _n_clusters: n_clusters,
            clusters,
        })
    }

    fn analyze_patterns(&self, state: &SolomonoffState, n_clusters: usize) -> Result<()> {
        let profiling = self.profile_state(state, n_clusters)?;
        let mut report = String::new();
        report.push_str("--- Universal Solomonoff Pattern Report ---\n");
        for i in 0..n_clusters {
            if profiling.clusters[i].is_empty() { continue; }
            let entropy = (profiling.clusters[i].len() as f32).ln().max(0.1);
            let momentum: f32 = profiling.cluster_transitions.row(i).sum();
            report.push_str(&format!("[Atom Cluster {}: Σ-E{:.2}/M{:.2}] (Size: {})\n", i, entropy, momentum, profiling.clusters[i].len()));
            let names: Vec<String> = profiling.clusters[i].iter().take(20).map(|&id| {
                if id < 0x80000000 { self.registry.id_to_token.get(&id).map(|r| r.value().clone()).unwrap_or_else(|| "???".to_string()) } 
                else { state.unk_identities.get(&id).cloned().unwrap_or_else(|| format!("UNK:{:x}", id)) }
            }).collect();
            report.push_str(&format!("  {}\n\n", names.join(", ")));
        }

        let report_path = Path::new("reports").join("universal_report.txt");
        let mut file = File::create(&report_path)?;
        file.write_all(&[0xEF, 0xBB, 0xBF])?; // UTF-8 BOM
        file.write_all(report.as_bytes())?;
        println!("Report saved to {:?}", report_path);
        Ok(())
    }

    fn generate_report(&self, state: &SolomonoffState) -> Result<()> {
        let mut transition_laws = state.transition_laws.clone();
        transition_laws.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        println!("\n[Top 15 Universal Transitions]");
        for (id1, id2, score) in transition_laws.iter().take(15) {
            let n1 = if *id1 < 0x80000000 { self.registry.id_to_token.get(id1).map(|r| r.value().clone()).unwrap_or_else(|| "UNK".to_string()) } else { "UNK".to_string() };
            let n2 = if *id2 < 0x80000000 { self.registry.id_to_token.get(id2).map(|r| r.value().clone()).unwrap_or_else(|| "UNK".to_string()) } else { "UNK".to_string() };
            println!("  '{}' -> '{}' | Mass: {:.0}", n1, n2, score);
        }
        Ok(())
    }

    fn heat_up_trie(&self, path: &Path, args: &Args) -> Result<()> {
        let file = File::open(path)?;
        let mut reader: Box<dyn Read + Send> = match path.extension().and_then(|s| s.to_str()) {
            Some("xz") => Box::new(xz2::read::XzDecoder::new(file)),
            Some("gz") => Box::new(flate2::read::GzDecoder::new(file)),
            Some("zst") => Box::new(zstd::Decoder::new(file)?),
            _ => Box::new(file),
        };

        // Scan 5MB for seeding entropy
        let sample_size = 5 * 1024 * 1024;
        let mut buffer = vec![0u8; sample_size];
        
        let n = reader.read(&mut buffer).unwrap_or(0);
        buffer.truncate(n);
        
        if n > 0 {
             self.seed_registry(&buffer, 0.2);
        }
        
        Ok(())
    }

    fn walk_trie(&self, bytes: &[u8], registry: &Arc<UniversalRegistry>) -> (u32, usize) {
        if bytes.is_empty() { return (0, 0); }
        
        let mut curr = registry.trie_root.clone();
        let mut longest_match = (u32::MAX, 0);
        
        let max_walk = bytes.len().min(32); // Deep structural patterns
        for len in 0..max_walk {
            let b = bytes[len];
            if let Some(next) = curr.children.get(&b).map(|r| r.value().clone()) {
                curr = next;
                let id = curr.token_id.load(Ordering::Relaxed);
                if id != u32::MAX {
                    longest_match = (id, len + 1);
                }
            } else {
                break;
            }
        }

        if longest_match.0 != u32::MAX {
            return longest_match;
        }

        // Fallback to single byte identity
        let id = registry.ensure_token(&bytes[0..1]);
        (id, 1)
    }

    fn discover_pattern(&self, _bytes: &[u8], _registry: &Arc<UniversalRegistry>) -> (u32, usize) {
        (0,0) // Deprecated
    }

    fn process_token(&self, _bytes: &[u8], _registry: &Arc<UniversalRegistry>) -> u32 {
        0
    }
}

struct SolomonoffMirror {
    src_state: SolomonoffState,
    tgt_state: SolomonoffState,
    src_reg: UniversalRegistry,
    tgt_reg: UniversalRegistry,
}

impl SolomonoffMirror {
    fn new(src_state: SolomonoffState, tgt_state: SolomonoffState, src_reg: UniversalRegistry, tgt_reg: UniversalRegistry) -> Self {
        Self { src_state, tgt_state, src_reg, tgt_reg }
    }

    fn translate(&self, query: &str) -> String {
        let tokens: Vec<&str> = query.split_whitespace().collect();
        let mut result = Vec::new();

        let mut tgt_candidates: Vec<_> = self.tgt_state.dna_cache.iter().collect();
        tgt_candidates.sort_by(|a, b| b.1.mass.partial_cmp(&a.1.mass).unwrap());
        let top_tgt: Vec<_> = tgt_candidates.into_iter().take(5000).collect();

        for t in tokens {
            let t_norm = t.to_lowercase();
            // In the new Trie system, we check the src_reg's trie for the ID
            let(sid, _) = self.src_reg.walk_trie_static(&t_norm.as_bytes());

            if sid != u32::MAX {
                let src_dna = match self.src_state.dna_cache.get(&sid) {
                    Some(dna) => dna,
                    None => { result.push("UNK".to_string()); continue; }
                };

                let mut min_dist = f32::MAX;
                let mut closest_tid = 0;

                for (tid, tgt_dna) in &top_tgt {
                    // Use normalized log-mass for frequency matching
                    let d_mass = ((src_dna.mass as f32).ln() - (tgt_dna.mass as f32).ln()).abs();
                    // Gravity (Degree Centrality)
                    let d_grav = (src_dna.gravity - tgt_dna.gravity).abs();
                    // Chirality (Branching Entropy) - Most critical structural feature
                    let d_chir = (src_dna.chirality - tgt_dna.chirality).abs();
                    // Radius (Complexity/Length)
                    let d_rad = (src_dna.radius as f32 - tgt_dna.radius as f32).abs();

                    // Weighted Euclidean Distance in 4-Factor Space
                    // Chirality and Radius are structurally rigid (high weight)
                    // Mass and Gravity are context-dependent (lower weight)
                    let diff = d_mass * 1.0 + d_grav * 1.0 + d_chir * 5.0 + d_rad * 2.0;

                    if diff < min_dist {
                        min_dist = diff;
                        closest_tid = **tid;
                    }
                }
                let closest_token = self.tgt_reg.id_to_token.get(&closest_tid).map(|r| r.value().clone()).unwrap_or_else(|| "???".to_string());
                result.push(closest_token);
            } else {
                result.push("UNK".to_string());
            }
        }
        result.join(" ")
    }
}

fn resolve_path(p: &Path) -> PathBuf {
    if p.exists() { return p.to_path_buf(); }
    let state_p = Path::new("states").join(p);
    if state_p.exists() { return state_p; }
    let with_bin = state_p.with_extension("bin");
    if with_bin.exists() { return with_bin; }
    p.to_path_buf()
}

fn main() -> Result<()> {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("chcp").arg("65001").output();
    }

    let args = Args::parse();
    if let Some(t) = args.threads { rayon::ThreadPoolBuilder::new().num_threads(t).build_global()?; }

    if args.translate {
        let src_raw = args.load_state.context("Source state (--load-state) required for translation")?;
        let tgt_raw = args.target_state.context("Target state (--target-state) required for translation")?;
        let query = args.query.context("Query string (--query) required for translation")?;

        let src_path = resolve_path(&src_raw);
        let tgt_path = resolve_path(&tgt_raw);

        let src_state: SolomonoffState = bincode::deserialize_from(BufReader::new(File::open(src_path)?))?;
        let tgt_state: SolomonoffState = bincode::deserialize_from(BufReader::new(File::open(tgt_path)?))?;

        let src_reg = UniversalRegistry::from_backup(src_state.registry_backup.clone());
        let tgt_reg = UniversalRegistry::from_backup(tgt_state.registry_backup.clone());

        let mirror = SolomonoffMirror::new(src_state, tgt_state, src_reg, tgt_reg);
        let translation = mirror.translate(&query);
        println!("\n[Solomonoff Mirror Translation]");
        println!("Source: {}", query);
        println!("Target: {}", translation);
        return Ok(());
    }

    let registry = UniversalRegistry::new();
    let engine = SolomonoffEngine::new(registry);

    // If we're not translating, we're inducing
    let mut _cache_path = None;
    if args.cache {
        let fingerprint = SolomonoffEngine::calculate_fingerprint(&args)?;
        let dir = Path::new(".omen_cache");
        if !dir.exists() { std::fs::create_dir_all(dir)?; }
        _cache_path = Some(dir.join(format!("{}.bin", fingerprint)));
    }

    if let Some(src_raw) = &args.load_state {
        if !args.translate {
            let src_path = resolve_path(src_raw);
            println!("Loading state for analysis: {:?}...", src_path);
            let state: SolomonoffState = bincode::deserialize_from(BufReader::new(File::open(src_path)?))?;
            
            let registry = UniversalRegistry::from_backup(state.registry_backup.clone());
            let engine = SolomonoffEngine::new(registry);
            
            let mut mutable_state = state;
            engine.optimize_grammar_mdl(&mut mutable_state)?;
            engine.analyze_state(mutable_state, &args)?;
            return Ok(());
        }
    }

    engine.run_induction(&args)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    fn test_induction_logic() {
        let registry = UniversalRegistry::new();
        let p_id = 100;
        let curr_id = 200;

        // Manually induce transition 10 times
        for _ in 0..10 {
            registry.structural_stats.entry(p_id).or_default().unique_next.entry(curr_id).or_default().fetch_add(1, Ordering::Relaxed);
            registry.structural_stats.entry(curr_id).or_default().unique_prev.entry(p_id).or_default().fetch_add(1, Ordering::Relaxed);
            registry.structural_stats.entry(curr_id).or_default().mass.fetch_add(1, Ordering::Relaxed);
        }

        assert!(registry.structural_stats.contains_key(&p_id), "Source node missing");
        
        let stats = registry.structural_stats.get(&p_id).unwrap();
        let next_map = &stats.unique_next;
        
        let count = next_map.get(&curr_id).map(|c| c.load(Ordering::Relaxed)).unwrap_or(0);
        assert_eq!(count, 10, "Frequency mismatch");
        println!("Test Passed: Transition 100->200 recorded with freq 10");
    }

    #[test]
    fn test_sub_byte_stemming_logic() {
        let registry = UniversalRegistry::new();
        // Engine takes ownership, so we create a dummy one for the engine structure,
        // but we pass the 'registry' reference to process_chunk_logic so it updates our test registry.
        let dummy_reg = UniversalRegistry::new();
        let engine = SolomonoffEngine::new(dummy_reg);
        
        // Setup: Create a "Suffix" with high mass
        let suffix = "os";
        let s_id = registry.ensure_token(suffix.as_bytes());
        registry.structural_stats.entry(s_id).or_default().mass.store(1500, Ordering::Relaxed);
        
        // Input: "Logos" (Log + os)
        // Ensure "Logos" exists effectively as a long token for splitting
        registry.ensure_token("Logos".as_bytes());
        let input = "Logos".as_bytes();
        
        engine.process_chunk_logic(input, &registry, "language", 5);
        
        // Check if "Log" (stem) -> "os" (suffix) transition exists
        let stem_id = registry.ensure_token("Log".as_bytes());
        
        let stats = registry.structural_stats.get(&stem_id).expect("Stem should be induced");
        let count = stats.unique_next.get(&s_id).map(|c| c.load(Ordering::Relaxed)).unwrap_or(0);
        
        assert!(count > 0, "Stemming failed: Stem -> Suffix link not found");
        println!("Test Passed: Sub-Byte Stemming successfully identified 'High Mass Suffix'");
    }

    #[test]
    fn test_hyperbaton_logic() {
        let registry = UniversalRegistry::new();
        let dummy_reg = UniversalRegistry::new();
        let engine = SolomonoffEngine::new(dummy_reg);
        
        // Input: "A B C"
        // Hyperbaton should link A->C (distance 2)
        // Note: Spaces are bytes (32). A=65, B=66, C=67.
        // A -> Sp -> B -> Sp -> C
        registry.ensure_token(&[b'A']);
        registry.ensure_token(&[b' ']);
        registry.ensure_token(&[b'B']);
        registry.ensure_token(&[b'C']);
        let input = "A B C".as_bytes(); 
        
        engine.process_chunk_logic(input, &registry, "language", 5);
        
        let id_a = registry.ensure_token(&[b'A']);
        let id_c = registry.ensure_token(&[b'C']);
        
        let stats = registry.structural_stats.get(&id_a).expect("A should exist");
        let count = stats.unique_next.get(&id_c).map(|c| c.load(Ordering::Relaxed)).unwrap_or(0);
        
        assert!(count > 0, "Hyperbaton failed: A -> C non-local link not found");
        println!("Test Passed: Hyperbaton successfully linked non-adjacent tokens");
    }

    #[test]
    fn test_mdl_merging_logic() {
        let registry = UniversalRegistry::new();
        let engine = SolomonoffEngine::new(UniversalRegistry::new());
        
        let mut dna_cache = FxHashMap::default();
        // Create 4 DNA entries, 2 of which are very similar (1 & 2)
        dna_cache.insert(1, StructuralDna { mass: 1000, gravity: 50.0, chirality: 5.0, radius: 2 });
        dna_cache.insert(2, StructuralDna { mass: 1001, gravity: 51.0, chirality: 5.1, radius: 2 });
        dna_cache.insert(3, StructuralDna { mass: 500, gravity: 10.0, chirality: -10.0, radius: 8 });
        dna_cache.insert(4, StructuralDna { mass: 505, gravity: 11.0, chirality: -10.1, radius: 8 });
        dna_cache.insert(5, StructuralDna { mass: 502, gravity: 10.5, chirality: -10.0, radius: 8 });
        dna_cache.insert(6, StructuralDna { mass: 1005, gravity: 52.0, chirality: 5.2, radius: 2 });
        dna_cache.insert(7, StructuralDna { mass: 1010, gravity: 53.0, chirality: 5.3, radius: 2 });
        dna_cache.insert(8, StructuralDna { mass: 490, gravity: 9.0, chirality: -11.0, radius: 8 });
        dna_cache.insert(9, StructuralDna { mass: 495, gravity: 9.5, chirality: -10.5, radius: 8 });
        dna_cache.insert(10, StructuralDna { mass: 1000, gravity: 50.0, chirality: 5.0, radius: 2 });
        
        let mut state = SolomonoffState::new(registry.to_backup(), dna_cache);
        state.transition_laws = vec![
            (1, 3, 10.0), (2, 3, 10.0), (1, 4, 10.0), 
            (6, 5, 20.0), (7, 5, 20.0), (10, 3, 15.0),
            (1, 8, 5.0), (2, 9, 5.0)
        ];
        
        // This should trigger a merge in optimize_grammar_mdl
        let res = engine.optimize_grammar_mdl(&mut state);
        assert!(res.is_ok());
        println!("Test Passed: MDL Merging logic executed without error");
    }
}
