##########################################################################################
# IMPORT

from __future__ import annotations
import argparse
import csv
import datetime
import difflib
import gzip
import hashlib
import html
import importlib.metadata
import json
import math
import os
import pickle
import re
import shutil
import sys
import tempfile
from urllib.request import urlopen
import unicodedata
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy
import pandas
try:
    import torch
except ModuleNotFoundError:
    torch = None
try:
    from sentence_transformers import CrossEncoder, SentenceTransformer
except ImportError:
    CrossEncoder = None
    SentenceTransformer = None
##########################################################################################
# FUNCTIONS


ENABLE_BOND = True
BOND_EMBED_MODEL = 'pankajrajdeo/bond-embed-v1-fp16'
BOND_EMBED_REVISION = os.environ.get('METAPPUCCINO_BOND_EMBED_REVISION', '').strip()
BOND_RERANK_REVISION = os.environ.get('METAPPUCCINO_BOND_RERANK_REVISION', '').strip()
BOND_RERANK_MODEL = 'AronowLab/BOND-reranker'
BOND_DEVICE = 'cuda' if torch is not None and torch.cuda.is_available() else 'cpu'
BOND_ALIAS_TOPK = 160
BOND_CANDIDATE_TOPK = 48
BOND_CORPUS_CHUNK = 50000
HUMAN_TAXON = 'NCBITaxon:9606'
CELLOSAURUS_MARK = '*'
MARKED_FIELDS = {'organ', 'disease', 'cell_type', 'biopsy_type'}
UNKNOWN_TOKENS = {'', 'unknown', 'unk', 'unspecified', 'missing', 'n/a', 'na', 'nan', 'none', 'null', 'not known', 'not available', 'not provided'}
INPUT_COLUMNS = ['run_accession', 'study_accession', 'instrument_platform', 'library_selection', 'library_strategy', 'base_count', 'sequencing_source', 'biopsy_site', 'bs_uberon_code', 'biopsy_type', 'cell_line', 'cell_type', 'organ', 'organ_uberon_code', 'disease', 'do_code', 'is_cancer', 'treatment', 'treatment_time', 'response', 'age', 'sex', 'ethnicity']
CORE_FIELDS = []
for annotation_column in INPUT_COLUMNS:
    CORE_FIELDS.append(annotation_column)
    if annotation_column == 'cell_line':
        CORE_FIELDS.append('cellosaurus_code')
    if annotation_column == 'cell_type':
        CORE_FIELDS.append('cl_code')
PROTECTED_FIELDS = ('response', 'age', 'sex', 'ethnicity')
TECHNICAL_FROM_SRA = ('library_selection', 'sequencing_source')
TECHNICAL_CANONICAL = ('library_strategy',)
SC_LABELS = {'single_cell_droplet_like', 'single_cell_plate_like', 'single_cell_unknown'}
MANDATORY_RAW_COVERAGE = 1.0
UNCHANGED_INPUT_FIELDS = set(INPUT_COLUMNS) - set(('library_selection', 'sequencing_source', 'library_strategy', 'cell_line', 'cell_type', 'organ', 'biopsy_site', 'disease', 'bs_uberon_code', 'organ_uberon_code', 'do_code'))
STAGE1_MODE = 'auto'
BOND_MODEL_REVISIONS = {}
NO_BOND_CACHE = False

OBO_URL = 'https://purl.obolibrary.org/obo/'
REFERENCE_URLS = {
    'cl.obo': OBO_URL + 'cl.obo',
    'doid.obo': OBO_URL + 'doid.obo',
    'doid.owl': OBO_URL + 'doid.owl',
    'ncbitaxon.obo': OBO_URL + 'ncbitaxon.obo',
    'uberon-basic.obo': OBO_URL + 'uberon/uberon-basic.obo',
    'uberon-human-view.obo': OBO_URL + 'uberon/subsets/human-view.obo',
    'uberon.owl': OBO_URL + 'uberon.owl',
    'cellosaurus.txt': 'https://ftp.expasy.org/databases/cellosaurus/cellosaurus.txt',
}

#read command line arguments
def parse_arguments():
    parser = argparse.ArgumentParser(description='Normalize Metappuccino metadata with BOND and manual dictionaries')
    parser.add_argument('--base_path', type=Path, required=True, help='input and work directory')
    parser.add_argument('--input', type=Path, nargs='+', help='completed metadata tables')
    parser.add_argument('--raw', type=Path, nargs='+', required=True, help='raw SRA metadata tables')
    parser.add_argument('--reference-dir', type=Path, required=True, help='ontology directory')
    parser.add_argument('--reference-manifest', type=Path, help='ontology checksum manifest')
    parser.add_argument('--manual-dir', type=Path, default=Path('/stockage/EQUIPES/SSFA/MEMBERS/fiona.hak/Metappuccino/data/manual_annot_dicts'), help='manual dictionaries')
    parser.add_argument('--mode', choices=('fresh', 'resume', 'auto'), default='fresh', help='normalization mode')
    parser.add_argument('--previous-stage1', type=Path, help='previous BOND results')
    parser.add_argument('--no-bond-cache', action='store_true', help='disable BOND cache')
    parser.add_argument('--expected-runs', type=int, help='expected run count')
    parser.add_argument('--overwrite', action='store_true', help='replace normalized table')
    parser.add_argument('--verbose', action='store_true', help='show progress')
    normalization_options = parser.parse_args()
    if normalization_options.mode == 'resume' and normalization_options.previous_stage1 is None:
        parser.error('--mode resume requires --previous-stage1')
    if normalization_options.previous_stage1 and (len(normalization_options.input or []) != 2 or len(normalization_options.raw) != 2):
        parser.error('historical resume needs two completed inputs and two RAW inputs, in 800k, 200k order')
    return normalization_options

#get current timestamp
def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

#calculate file checksum
def sha256_file(path: Path, chunk: int=8 * 1024 * 1024) -> str:
    file_digest = hashlib.sha256()
    with path.open('rb') as input_stream:
        while True:
            file_chunk = input_stream.read(chunk)
            if not file_chunk:
                break
            file_digest.update(file_chunk)
    return file_digest.hexdigest()

#collapse repeated whitespace
def norm_space(input_value) -> str:
    return re.sub('\\s+', ' ', '' if input_value is None else str(input_value)).strip()

#remove cellosaurus provenance marker
def strip_cello_mark(input_value: str) -> str:
    cleaned_text = norm_space(input_value)
    return cleaned_text[:-1].rstrip() if cleaned_text.endswith(CELLOSAURUS_MARK) else cleaned_text

#identify unknown annotations
def is_unknown(input_value) -> bool:
    cleaned_text = strip_cello_mark(input_value).casefold().replace('_', ' ').strip()
    return cleaned_text in UNKNOWN_TOKENS or cleaned_text == 'not applicable'

#identify fields eligible for completion
def is_missing_for_fill(input_value) -> bool:
    cleaned_text = strip_cello_mark(input_value).casefold().replace('_', ' ').strip()
    return cleaned_text in UNKNOWN_TOKENS or not cleaned_text

#prepare text for comparison
def norm_text(input_value) -> str:
    cleaned_text = strip_cello_mark(input_value)
    cleaned_text = html.unescape(cleaned_text)
    cleaned_text = unicodedata.normalize('NFKC', cleaned_text).casefold()
    cleaned_text = re.sub('[‐‑‒–—−]', '-', cleaned_text)
    return re.sub('\\s+', ' ', cleaned_text).strip()
GREEK = {'α': ' alpha ', 'β': ' beta ', 'γ': ' gamma ', 'δ': ' delta ', 'ε': ' epsilon ', 'κ': ' kappa ', 'λ': ' lambda ', 'μ': ' mu ', 'π': ' pi ', 'σ': ' sigma ', 'τ': ' tau ', 'φ': ' phi ', 'χ': ' chi ', 'ω': ' omega '}

#singularize cell names
def singularize_cell_token(word_token: str) -> str:
    if word_token == 'cells':
        return 'cell'
    if word_token == 'nuclei':
        return 'nucleus'
    if 3 <= len(word_token) <= 5 and word_token.endswith('s'):
        return word_token[:-1]
    if word_token.endswith('ocytes') and len(word_token) > 7:
        return word_token[:-1]
    if word_token.endswith('blasts') and len(word_token) > 7:
        return word_token[:-1]
    if word_token.endswith('phages') and len(word_token) > 7:
        return word_token[:-1]
    if word_token.endswith('neurons') and len(word_token) > 7:
        return word_token[:-1]
    if word_token.endswith('cytes') and len(word_token) > 6:
        return word_token[:-1]
    if word_token.endswith('s') and len(word_token) > 4 and (not word_token.endswith(('ss', 'sis', 'itis', 'osis', 'asis', 'esis', 'us', 'ics'))):
        return word_token[:-1]
    return word_token

#prepare exact text matching
def norm_exact(input_value) -> str:
    cleaned_text = strip_cello_mark(input_value)
    cleaned_text = html.unescape(cleaned_text)
    for greek_letter, letter_name in GREEK.items():
        cleaned_text = cleaned_text.replace(greek_letter, letter_name).replace(greek_letter.upper(), letter_name)
    cleaned_text = unicodedata.normalize('NFKD', cleaned_text)
    cleaned_text = ''.join((character for character in cleaned_text if not unicodedata.combining(character))).casefold()
    cleaned_text = re.sub('[‐‑‒–—−]', '-', cleaned_text)
    cleaned_text = cleaned_text.replace('+', ' positive ')
    cleaned_text = re.sub('(?<=\\w)-(?=\\s|$)', ' negative ', cleaned_text)
    cleaned_text = cleaned_text.replace('_', ' ').replace('/', ' ').replace('&', ' and ')
    cleaned_text = cleaned_text.replace('-', ' ')
    cleaned_text = re.sub('[^0-9a-z\\s]', ' ', cleaned_text)
    return re.sub('\\s+', ' ', cleaned_text).strip()

#prepare exact cell matching
def norm_exact_cell(input_value) -> str:
    return ' '.join((singularize_cell_token(word_token) for word_token in norm_exact(input_value).split()))

#prepare cell line names
def norm_cell_line(input_value) -> str:
    cleaned_text = strip_cello_mark(input_value)
    cleaned_text = html.unescape(cleaned_text)
    cleaned_text = unicodedata.normalize('NFKC', cleaned_text).casefold().strip()
    cleaned_text = re.sub('[‐‑‒–—−]', '-', cleaned_text)
    cleaned_text = re.sub('\\s+', ' ', cleaned_text)
    return cleaned_text

#split independent annotations
def split_semicolon(input_value) -> List[str]:
    cleaned_text = html.unescape(norm_space(input_value))
    if not cleaned_text:
        return []
    annotation_parts = []
    component_characters = []
    depths = [0, 0, 0]
    quote = None
    escaped = False
    #keep separators inside nested expressions
    for character_index, character in enumerate(cleaned_text):
        if escaped:
            component_characters.append(character)
            escaped = False
            continue
        if character == '\\':
            component_characters.append(character)
            escaped = True
            continue
        if quote:
            component_characters.append(character)
            if character == quote:
                quote = None
            continue
        if character in {'"', "'"}:
            quote = character
            component_characters.append(character)
            continue
        if character == '(':
            depths[0] += 1
        elif character == ')':
            depths[0] = max(0, depths[0] - 1)
        elif character == '[':
            depths[1] += 1
        elif character == ']':
            depths[1] = max(0, depths[1] - 1)
        elif character == '{':
            depths[2] += 1
        elif character == '}':
            depths[2] = max(0, depths[2] - 1)
        elif character == ';' and sum(depths) == 0:
            previous_character = cleaned_text[character_index - 1] if character_index > 0 else ''
            next_character = cleaned_text[character_index + 1] if character_index + 1 < len(cleaned_text) else ''
            compact_literal = previous_character.isalnum() and next_character.isalnum()
            if compact_literal:
                component_characters.append(character)
                continue
            annotation_part = ''.join(component_characters).strip()
            if annotation_part:
                annotation_parts.append(annotation_part)
            component_characters = []
            continue
        component_characters.append(character)
    annotation_part = ''.join(component_characters).strip()
    if annotation_part:
        annotation_parts.append(annotation_part)
    return annotation_parts

#remove duplicates in order
def dedup_preserve_order(values: Sequence[str]) -> List[str]:
    seen = set()
    results = []
    for annotation_value in values:
        lookup_key = norm_text(annotation_value)
        if lookup_key and lookup_key not in seen:
            seen.add(lookup_key)
            results.append(norm_space(annotation_value))
    return results

#compare label similarity
def lexical_score(source_label: str, target_label_text: str) -> float:
    normalized_source = norm_exact(source_label)
    normalized_target = norm_exact(target_label_text)
    if not normalized_source or not normalized_target:
        return 0.0
    if normalized_source == normalized_target:
        return 1.0
    sequence_similarity = difflib.SequenceMatcher(None, normalized_source, normalized_target).ratio()
    source_words = set(normalized_source.split())
    target_words = set(normalized_target.split())
    shared_word_count = len(source_words & target_words)
    precision = shared_word_count / len(target_words) if target_words else 0.0
    recall = shared_word_count / len(source_words) if source_words else 0.0
    word_overlap_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return max(sequence_similarity, word_overlap_score)
GENERIC_MATCH_STOPWORDS = {'a', 'an', 'the', 'of', 'and', 'or', 'in', 'on', 'for', 'to', 'with', 'without', 'by', 'from', 'associated', 'related', 'disease', 'syndrome'}
SPECIFICITY_TOKENS = {'acute', 'chronic', 'primary', 'secondary', 'metastatic', 'metastasis', 'invasive', 'noninvasive', 'juvenile', 'adult', 'fetal', 'embryonic', 'left', 'right', 'upper', 'lower', 'proximal', 'distal', 'superficial', 'deep', 'papillary', 'follicular', 'ductal', 'lobular', 'squamous', 'basal', 'small', 'large', 'diffuse', 'triple', 'positive', 'negative', 'wildtype', 'mutant', 'refractory', 'recurrent', 'familial', 'sporadic', 'malignant', 'benign', 'multiforme', 'localized', 'systemic', 'limited'}
QUALIFIER_PATTERNS = {'type': re.compile('\\btype\\s*([0-9ivx]+)\\b', re.I), 'stage': re.compile('\\bstage\\s*([0-9ivx]+)\\b', re.I), 'grade': re.compile('\\bgrade\\s*([0-9ivx]+)\\b', re.I), 'group': re.compile('\\bgroup\\s*([0-9ivx]+)\\b', re.I), 'class': re.compile('\\bclass\\s*([0-9ivx]+)\\b', re.I)}

#compact an alias
def compact_alias(value: str) -> str:
    return re.sub('[^A-Za-z0-9]+', '', strip_cello_mark(value))

#detect ambiguous abbreviations
def is_short_or_acronym(value: str) -> bool:
    raw = strip_cello_mark(value).strip()
    comp = compact_alias(raw)
    if not comp:
        return True
    words = re.findall('[A-Za-z0-9]+', raw)
    if len(words) == 1 and len(comp) <= 4:
        return True
    letters = re.sub('[^A-Za-z]', '', raw)
    if letters and len(words) <= 2 and (len(comp) <= 8) and (letters.upper() == letters):
        return True
    return False

#extract label initials
def canonical_initialism(label: str) -> str:
    words = [word for word in re.findall('[A-Za-z0-9]+', strip_cello_mark(label)) if word.casefold() not in GENERIC_MATCH_STOPWORDS]
    return ''.join((word[0] for word in words if word)).upper()

#extract biological qualifiers
def qualifier_signature(text: str) -> Dict[str, Set[str]]:
    cleaned_text = norm_exact(text)
    results: Dict[str, Set[str]] = defaultdict(set)
    for key, search_pattern in QUALIFIER_PATTERNS.items():
        for pattern_match in search_pattern.finditer(cleaned_text):
            results[key].add(pattern_match.group(1).casefold())
    if 'positive' in cleaned_text.split():
        results['polarity'].add('positive')
    if 'negative' in cleaned_text.split():
        results['polarity'].add('negative')
    if 'wildtype' in cleaned_text.split() or ('wild' in cleaned_text.split() and 'type' in cleaned_text.split()):
        results['variant_status'].add('wildtype')
    if 'mutant' in cleaned_text.split() or 'mutation' in cleaned_text.split():
        results['variant_status'].add('mutant')
    return results

#detect conflicting qualifiers
def qualifier_conflict(source: str, target: str) -> bool:
    source_qualifiers = qualifier_signature(source)
    target_qualifiers = qualifier_signature(target)
    for key in set(source_qualifiers) & set(target_qualifiers):
        if source_qualifiers[key] and target_qualifiers[key] and source_qualifiers[key].isdisjoint(target_qualifiers[key]):
            return True
    return False

#extract informative words
def informative_tokens(text: str) -> Set[str]:
    return {token_value for token_value in norm_exact(text).split() if token_value not in GENERIC_MATCH_STOPWORDS and len(token_value) > 1}

#detect lost biological detail
def granularity_loss_risk(source: str, target: str) -> bool:
    source_tokens = informative_tokens(source)
    target_tokens = informative_tokens(target)
    dropped = source_tokens - target_tokens
    if not dropped:
        return False
    if any((token_value in SPECIFICITY_TOKENS for token_value in dropped)):
        return True
    source_qualifiers = qualifier_signature(source)
    target_qualifiers = qualifier_signature(target)
    if source_qualifiers and any((lookup_key not in target_qualifiers or not source_qualifiers[lookup_key].issubset(target_qualifiers[lookup_key]) for lookup_key in source_qualifiers)):
        return True
    return len(dropped) >= 2 and len(target_tokens) + 1 < len(source_tokens) or (len(dropped) >= 1 and len(target_tokens) == 1 and (len(source_tokens) >= 2))

#detect unsupported added detail
def candidate_adds_unjustified_specificity(source: str, target: str) -> bool:
    source_tokens = informative_tokens(source)
    target_tokens = informative_tokens(target)
    added = target_tokens - source_tokens
    if not added:
        return False
    if len(source_tokens) <= 1 and len(added) >= 1:
        return True
    return len(added) >= 2 and lexical_score(source, target) < 0.93

#check exact synonym specificity
def safe_exact_synonym(field: str, source: str, target_label: str) -> bool:
    if qualifier_conflict(source, target_label):
        return False
    if field == 'cell_type':
        comp = compact_alias(source).upper()
        initialism = canonical_initialism(target_label)
        comp_singular = comp[:-1] if comp.endswith('S') and len(comp) > 2 else comp
        src_has_cell = bool(re.search('\\bcells?\\b', norm_text(source)))
        if len(comp_singular) >= 2 and comp_singular == initialism or (src_has_cell and len(initialism) >= 3 and (comp_singular.replace('CELL', '') == initialism[:-1])):
            return True
    if is_short_or_acronym(source):
        return False
    if candidate_adds_unjustified_specificity(source, target_label):
        return False
    return True

#collect human taxonomic ancestors
def human_taxon_ancestors(ncbi_obo: Path) -> Set[str]:
    parents = {}
    current = None
    with ncbi_obo.open('r', encoding='utf-8', errors='replace') as input_stream:
        for line in input_stream:
            line = line.rstrip('\n')
            if line == '[Term]':
                current = None
            elif line.startswith('id: NCBITaxon:'):
                current = line[4:].strip()
            elif current and line.startswith('is_a: NCBITaxon:'):
                parents[current] = line[6:].split(' ! ', 1)[0].strip()
    results = {HUMAN_TAXON}
    current_term = HUMAN_TAXON
    safety = 0
    while current_term in parents and safety < 200:
        current_term = parents[current_term]
        if current_term in results:
            break
        results.add(current_term)
        safety += 1
    return results

@dataclass
class Synonym:
    text: str
    scope: str

@dataclass
class Concept:
    code: str
    label: str
    synonyms: List[Synonym] = field(default_factory=list)
    definition: str = ''
    is_a: List[str] = field(default_factory=list)
    part_of: List[str] = field(default_factory=list)
    relations: Dict[str, List[str]] = field(default_factory=dict)
    only_in_taxon: List[str] = field(default_factory=list)
    never_in_taxon: List[str] = field(default_factory=list)

class BondOntology:

    #index ontology concepts
    def __init__(self, name: str, concepts: List[Concept], obsolete_replacements=None, obsolete_aliases=None):
        self.name = name
        self.concepts = concepts
        self.code_to_idx = {ontology_concept.code: concept_position for concept_position, ontology_concept in enumerate(concepts)}
        self.is_a = defaultdict(set)
        self.part_of = defaultdict(set)
        self.exact_name_index = defaultdict(list)
        self.exact_syn_index = defaultdict(list)
        self.all_alias_index = defaultdict(list)
        self.alias_texts = []
        self.alias_to_concept = []
        self.obsolete_replacements = obsolete_replacements or {}
        self.obsolete_aliases = obsolete_aliases or []
        self.obsolete_exact_index = defaultdict(list)
        self._anc_cache = {}
        self._part_cache = {}
        self._key = norm_exact_cell if self.name == 'CL' else norm_exact
        for concept_position, ontology_concept in enumerate(concepts):
            self.is_a[ontology_concept.code].update(ontology_concept.is_a)
            self.part_of[ontology_concept.code].update(ontology_concept.part_of)
            name_key = self._key(ontology_concept.label)
            if name_key:
                self.exact_name_index[name_key].append(concept_position)
                self.all_alias_index[name_key].append((concept_position, 'name', ontology_concept.label, 'EXACT'))
                self.alias_texts.append(ontology_concept.label)
                self.alias_to_concept.append(concept_position)
            for reference_synonym in ontology_concept.synonyms:
                synonym_key = self._key(reference_synonym.text)
                if not synonym_key:
                    continue
                if reference_synonym.scope == 'EXACT':
                    self.exact_syn_index[synonym_key].append(concept_position)
                self.all_alias_index[synonym_key].append((concept_position, 'synonym', reference_synonym.text, reference_synonym.scope))
                self.alias_texts.append(reference_synonym.text)
                self.alias_to_concept.append(concept_position)
        for old_text, replacement_code in self.obsolete_aliases:
            if replacement_code not in self.code_to_idx:
                continue
            lookup_key = self._key(old_text)
            if lookup_key:
                self.obsolete_exact_index[lookup_key].append(replacement_code)

    #find concept by code
    def concept(self, code: str) -> Optional[Concept]:
        concept_position = self.code_to_idx.get(code)
        return None if concept_position is None else self.concepts[concept_position]

    #find exact ontology match
    def exact_match(self, value: str):
        lookup_key = self._key(value)
        if not lookup_key:
            return None
        names = sorted(set(self.exact_name_index.get(lookup_key, [])))
        if len(names) == 1:
            return (names[0], self.concepts[names[0]], 'exact_name')
        synonym_texts = sorted(set(self.exact_syn_index.get(lookup_key, [])))
        if not names and len(synonym_texts) == 1:
            return (synonym_texts[0], self.concepts[synonym_texts[0]], 'exact_synonym')
        return None

    #resolve obsolete ontology terms
    def obsolete_match(self, value: str):
        lookup_key = self._key(value)
        codes = sorted(set(self.obsolete_exact_index.get(lookup_key, [])))
        if len(codes) != 1:
            return None
        ontology_concept = self.concept(codes[0])
        return (ontology_concept.code, ontology_concept) if ontology_concept else None

    #collect classification ancestors
    def is_a_ancestors(self, code: str) -> Set[str]:
        if code in self._anc_cache:
            return self._anc_cache[code]
        seen = set()
        stack = list(self.is_a.get(code, ()))
        while stack:
            parent_code = stack.pop()
            if parent_code in seen:
                continue
            seen.add(parent_code)
            stack.extend(self.is_a.get(parent_code, ()))
        self._anc_cache[code] = seen
        return seen

    #collect anatomical ancestors
    def part_of_ancestors(self, code: str) -> Set[str]:
        if code in self._part_cache:
            return self._part_cache[code]
        seen = set()
        stack = list(self.part_of.get(code, ()))
        while stack:
            parent_code = stack.pop()
            if parent_code in seen:
                continue
            seen.add(parent_code)
            stack.extend(self.part_of.get(parent_code, ()))
        self._part_cache[code] = seen
        return seen

    #compare ontology lineages
    def related_is_a(self, first_code: str, second_code: str) -> bool:
        return first_code == second_code or first_code in self.is_a_ancestors(second_code) or second_code in self.is_a_ancestors(first_code)

#read ontology for matching
def parse_bond_obo(path: Path, prefix: str, human_taxa: Set[str]) -> BondOntology:
    concepts: List[Concept] = []
    obsolete_replacements = {}
    obsolete_aliases = []
    obsolete_terms = []
    current = None

    #store current ontology term
    def flush(term):
        if not term:
            return
        code = term.get('id', '')
        label = term.get('name', '')
        if not code.startswith(prefix) or not label:
            return
        if term.get('obsolete'):
            replacement_codes = term.get('replaced_by', [])
            if len(replacement_codes) == 1:
                replacement = replacement_codes[0]
                obsolete_replacements[code] = replacement
                obsolete_terms.append({'label': label, 'synonyms': list(term.get('synonyms', [])), 'replacement': replacement, 'only_in_taxon': list(term.get('only_in_taxon', [])), 'never_in_taxon': list(term.get('never_in_taxon', [])), 'parents': list(term.get('is_a', [])) + list(term.get('part_of', []))})
            return
        concepts.append(Concept(code=code, label=label, synonyms=term.get('synonyms', []), definition=term.get('definition', ''), is_a=list(dict.fromkeys(term.get('is_a', []))), part_of=list(dict.fromkeys(term.get('part_of', []))), relations={relation_name: list(dict.fromkeys(relation_targets)) for relation_name, relation_targets in term.get('relations', {}).items()}, only_in_taxon=list(dict.fromkeys(term.get('only_in_taxon', []))), never_in_taxon=list(dict.fromkeys(term.get('never_in_taxon', [])))))
    with path.open('r', encoding='utf-8', errors='replace') as input_stream:
        #read one ontology term at once
        for raw in input_stream:
            line = raw.rstrip('\n')
            if line == '[Term]':
                flush(current)
                current = {'synonyms': [], 'is_a': [], 'part_of': [], 'relations': defaultdict(list), 'only_in_taxon': [], 'never_in_taxon': [], 'replaced_by': [], 'obsolete': False}
                continue
            if line.startswith('[') and line != '[Term]':
                flush(current)
                current = None
                continue
            if current is None:
                continue
            if line.startswith('id: '):
                current['id'] = line[4:].strip()
            elif line.startswith('name: '):
                current['name'] = line[6:].strip()
            elif line.startswith('def: '):
                pattern_match = re.match('^def:\\s+"((?:\\\\.|[^"])*)"', line)
                if pattern_match:
                    current['definition'] = pattern_match.group(1).replace('\\"', '"')
            elif line.startswith('synonym: '):
                pattern_match = re.match('^synonym:\\s+"((?:\\\\.|[^"])*)"\\s+(EXACT|BROAD|NARROW|RELATED)', line)
                if pattern_match:
                    current['synonyms'].append(Synonym(pattern_match.group(1).replace('\\"', '"'), pattern_match.group(2)))
            elif line.startswith('is_a: '):
                parent_code = line[6:].split(' ! ', 1)[0].strip()
                if parent_code.startswith(prefix):
                    current['is_a'].append(parent_code)
            elif line.startswith('relationship: '):
                relationship = line[len('relationship: '):].split(' ! ', 1)[0].strip().split()
                if len(relationship) >= 2:
                    relation_type = relationship[0]
                    target = relationship[1]
                    current['relations'][relation_type].append(target)
                    normalized_relation = relation_type.replace('_', ':')
                    if relation_type in {'part_of', 'BFO:0000050'} or normalized_relation == 'BFO:0000050':
                        if target.startswith(prefix):
                            current['part_of'].append(target)
                    if relation_type in {'only_in_taxon', 'RO:0002160'} or normalized_relation == 'RO:0002160':
                        if target.startswith('NCBITaxon:'):
                            current['only_in_taxon'].append(target)
                    if relation_type in {'never_in_taxon', 'RO:0002161'} or normalized_relation == 'RO:0002161':
                        if target.startswith('NCBITaxon:'):
                            current['never_in_taxon'].append(target)
            elif line == 'is_obsolete: true':
                current['obsolete'] = True
            elif line.startswith('replaced_by: '):
                current['replaced_by'].append(line[len('replaced_by: '):].strip())
        flush(current)
    by_code = {ontology_concept.code: ontology_concept for ontology_concept in concepts}
    constraint_cache: Dict[str, Tuple[Set[str], Set[str]]] = {}

    #inherit species constraints
    def inherited_taxon_constraints(code: str, visiting=None) -> Tuple[Set[str], Set[str]]:
        if code in constraint_cache:
            return constraint_cache[code]
        if visiting is None:
            visiting = set()
        if code in visiting:
            return (set(), set())
        visiting = set(visiting)
        visiting.add(code)
        ontology_concept = by_code.get(code)
        if ontology_concept is None:
            return (set(), set())
        only = set(ontology_concept.only_in_taxon)
        never = set(ontology_concept.never_in_taxon)
        for parent in list(ontology_concept.is_a) + list(ontology_concept.part_of):
            if parent not in by_code:
                continue
            parent_constraints = inherited_taxon_constraints(parent, visiting)
            inherited_allowed_taxa = parent_constraints[0]
            inherited_excluded_taxa = parent_constraints[1]
            only.update(inherited_allowed_taxa)
            never.update(inherited_excluded_taxa)
        constraint_cache[code] = (only, never)
        return (only, never)
    human_concepts = []
    excluded_taxon = 0
    #exclude concepts incompatible with human ancestry
    for ontology_concept in concepts:
        taxon_constraints = inherited_taxon_constraints(ontology_concept.code)
        only = taxon_constraints[0]
        never = taxon_constraints[1]
        incompatible_only = any((taxon_code not in human_taxa for taxon_code in only))
        incompatible_never = any((taxon_code in human_taxa for taxon_code in never))
        if incompatible_only or incompatible_never:
            excluded_taxon += 1
            continue
        human_concepts.append(ontology_concept)
    human_codes = {ontology_concept.code for ontology_concept in human_concepts}
    for obsolete_term in obsolete_terms:
        replacement = obsolete_term['replacement']
        if replacement not in human_codes:
            continue
        only = set(obsolete_term['only_in_taxon'])
        never = set(obsolete_term['never_in_taxon'])
        for parent in obsolete_term['parents']:
            if parent in by_code:
                parent_constraints = inherited_taxon_constraints(parent)
                inherited_allowed_taxa = parent_constraints[0]
                inherited_excluded_taxa = parent_constraints[1]
                only.update(inherited_allowed_taxa)
                never.update(inherited_excluded_taxa)
        if any((taxon_code not in human_taxa for taxon_code in only)) or any((taxon_code in human_taxa for taxon_code in never)):
            continue
        if obsolete_term['label']:
            obsolete_aliases.append((obsolete_term['label'], replacement))
        for reference_synonym in obsolete_term['synonyms']:
            if reference_synonym.scope == 'EXACT':
                obsolete_aliases.append((reference_synonym.text, replacement))
    print(f"[parse] {prefix.rstrip(':')} non-human-only concepts excluded: {excluded_taxon}", flush=True)
    return BondOntology(prefix.rstrip(':'), human_concepts, obsolete_replacements, obsolete_aliases)

#convert ontology identifier
def iri_to_curie(node) -> Optional[str]:
    from rdflib import URIRef
    if not isinstance(node, URIRef):
        return None
    base = 'http://purl.obolibrary.org/obo/'
    text = str(node)
    if not text.startswith(base):
        return None
    tail = text[len(base):]
    if '_' not in tail:
        return None
    identifier_parts = tail.split('_', 1)
    prefix = identifier_parts[0]
    local = identifier_parts[1]
    return f'{prefix}:{local}'

#read linked ontology list
def rdf_list_items(graph: Graph, head):
    from rdflib import Graph
    from rdflib.collection import Collection
    try:
        return list(Collection(graph, head))
    except Exception:
        return []

#extract anatomical locations
def restriction_locations(graph: Graph, node, visited=None) -> Dict[str, Set[str]]:
    from rdflib import BNode, Graph, OWL
    if visited is None:
        visited = set()
    if node in visited:
        return defaultdict(set)
    visited.add(node)
    results: Dict[str, Set[str]] = defaultdict(set)
    if not isinstance(node, BNode):
        return results
    ontology_property = iri_to_curie(graph.value(node, OWL.onProperty))
    if ontology_property in {'RO:0004026', 'RO:0004027'}:
        filler_node = graph.value(node, OWL.someValuesFrom)
        filler = iri_to_curie(filler_node)
        if filler and filler.startswith('UBERON:'):
            results[ontology_property].add(filler)
    for list_pred in (OWL.intersectionOf, OWL.unionOf):
        head = graph.value(node, list_pred)
        if head is not None:
            for item in rdf_list_items(graph, head):
                child = restriction_locations(graph, item, visited)
                for relationship, annotation_values in child.items():
                    results[relationship].update(annotation_values)
    return results

#add known disease locations
def enrich_doid_locations_from_owl(doid: BondOntology, path: Path) -> BondOntology:
    from rdflib import BNode, Graph, OWL, RDF, RDFS
    graph = Graph()
    graph.parse(str(path))
    added = 0
    for subject in graph.subjects(RDF.type, OWL.Class):
        code = iri_to_curie(subject)
        if not code or not code.startswith('DOID:') or code not in doid.code_to_idx:
            continue
        found: Dict[str, Set[str]] = defaultdict(set)
        for parent in graph.objects(subject, RDFS.subClassOf):
            if isinstance(parent, BNode):
                observed_value = restriction_locations(graph, parent)
                for relationship, annotation_values in observed_value.items():
                    found[relationship].update(annotation_values)
        for expression_value in graph.objects(subject, OWL.equivalentClass):
            observed_value = restriction_locations(graph, expression_value)
            for relationship, annotation_values in observed_value.items():
                found[relationship].update(annotation_values)
        if not found:
            continue
        ontology_concept = doid.concept(code)
        for relationship, annotation_values in found.items():
            before = set(ontology_concept.relations.get(relationship, []))
            merged = sorted(before | annotation_values)
            ontology_concept.relations[relationship] = merged
            added += len(set(merged) - before)
    print(f'[parse] DOID OWL location restrictions added: {added}', flush=True)
    return doid

@dataclass
class CellLineRecord:
    code: str
    name: str
    synonyms: List[str]
    taxids: List[str]
    category: str = ''
    parents: List[str] = field(default_factory=list)
    diseases: List[Tuple[str, str, str]] = field(default_factory=list)
    age: str = ''
    sex: str = ''
    ethnicity: str = ''
    localization: str = ''
    biopsy_type: str = ''
    biopsy_site: str = ''
    uberon_code: str = ''
    cell_type: str = ''
    cl_code: str = ''

class CellosaurusIndex:

    #index cell line records
    def __init__(self, records: List[CellLineRecord]):
        self.records = records
        self.by_code = {cell_record.code: cell_record for cell_record in records}
        self.name_index = defaultdict(list)
        self.syn_index = defaultdict(list)
        self.alias_texts = []
        self.alias_to_record = []
        for row_index, cell_record in enumerate(records):
            lookup_key = norm_cell_line(cell_record.name)
            self.name_index[lookup_key].append(row_index)
            self.alias_texts.append(cell_record.name)
            self.alias_to_record.append(row_index)
            for alias_name in cell_record.synonyms:
                lookup_key = norm_cell_line(alias_name)
                if lookup_key:
                    self.syn_index[lookup_key].append(row_index)
                    self.alias_texts.append(alias_name)
                    self.alias_to_record.append(row_index)

    #find exact cell line
    def exact_match(self, value: str):
        lookup_key = norm_cell_line(value)
        names = sorted(set(self.name_index.get(lookup_key, [])))
        if len(names) == 1:
            return (names[0], self.records[names[0]], 'exact_name')
        synonym_texts = sorted(set(self.syn_index.get(lookup_key, [])))
        if not names and len(synonym_texts) == 1:
            return (synonym_texts[0], self.records[synonym_texts[0]], 'exact_synonym')
        return None

#extract population and ancestry
def _parse_population_and_ancestry(cc_lines: List[str]) -> str:
    population = ''
    ancestry = ''
    for line in cc_lines:
        if line.startswith('Population:'):
            population = line.split(':', 1)[1].strip().rstrip('.')
        elif line.startswith('Genome ancestry:'):
            ancestry = line.split(':', 1)[1].strip().rstrip('.')
    if ancestry:
        groups = defaultdict(float)
        for item in ancestry.split(';'):
            item = item.strip()
            pattern_match = re.match('(.+?)\\s*=\\s*([0-9.]+)%', item)
            if not pattern_match:
                continue
            key = pattern_match.group(1).casefold()
            field_value = float(pattern_match.group(2))
            if 'afric' in key:
                groups['African'] += field_value
            elif 'native american' in key or 'american' in key:
                groups['American'] += field_value
            elif 'asian' in key:
                groups['Asian'] += field_value
            elif 'europe' in key:
                groups['European'] += field_value
        if groups:
            largest_group = max(groups.items(), key=lambda input_value: input_value[1])
            best = largest_group[0]
            percentage = largest_group[1]
            if percentage >= 80:
                return best
    return population

#read human cell lines
def parse_cellosaurus_human(path: Path) -> CellosaurusIndex:
    records = []
    block = []

    #store human cell line
    def flush(lines: List[str]):
        if not lines:
            return
        source_record = {'SY': [], 'OX': [], 'HI': [], 'DI': [], 'CC': []}
        for line in lines:
            if len(line) < 5:
                continue
            tag = line[:2]
            field_value = line[5:].strip() if len(line) >= 5 else ''
            if tag in {'SY', 'OX', 'HI', 'DI', 'CC'}:
                source_record[tag].append(field_value)
            else:
                source_record[tag] = field_value
        taxids = []
        for organism_line in source_record.get('OX', []):
            taxids.extend(re.findall('NCBI_TaxID=(\\d+)', organism_line))
        if '9606' not in taxids:
            return
        code = str(source_record.get('AC', '')).split(';', 1)[0].strip()
        name = str(source_record.get('ID', '')).strip()
        if not code.startswith('CVCL_') or not name:
            return
        synonym_texts = []
        for synonym_line in source_record.get('SY', []):
            synonym_texts.extend([record_part.strip() for record_part in synonym_line.split(';') if record_part.strip()])
        parents = []
        for hierarchy_line in source_record.get('HI', []):
            pattern_match = re.match('(CVCL_[A-Z0-9]+)', hierarchy_line)
            if pattern_match:
                parents.append(pattern_match.group(1))
        diseases = []
        for disease_line in source_record.get('DI', []):
            parts = [record_part.strip() for record_part in disease_line.split(';')]
            if len(parts) >= 3:
                diseases.append((parts[0], parts[1], '; '.join(parts[2:]).strip()))
            elif len(parts) == 2:
                diseases.append((parts[0], '', parts[1]))
        comment_line = source_record.get('CC', [])
        ethnicity = _parse_population_and_ancestry(comment_line)
        localization = ''
        biopsy_type = ''
        biopsy_site = ''
        uberon_code = ''
        cell_type = ''
        cl_code = ''
        for comment_text in comment_line:
            if comment_text.startswith('From:'):
                localization = comment_text.split(':', 1)[1].strip().rstrip('.')
            elif comment_text.startswith('Derived from site:'):
                payload = comment_text.split(':', 1)[1].strip().rstrip('.')
                parts = [record_part.strip() for record_part in payload.split(';') if record_part.strip()]
                if parts:
                    disposition = parts[0].casefold()
                    if disposition == 'metastatic':
                        biopsy_type = 'metastasis'
                    elif disposition == 'in situ':
                        biopsy_type = 'blood' if any(('blood' in record_part.casefold() for record_part in parts[1:])) else 'primary'
                site_parts = [record_part for record_part in parts[1:] if not record_part.startswith('UBERON=')]
                if site_parts:
                    biopsy_site = site_parts[0]
                pattern_match = re.search('UBERON=(UBERON[:_][0-9]+)', payload)
                if pattern_match:
                    uberon_code = pattern_match.group(1).replace('_', ':')
            elif comment_text.startswith('Cell type:'):
                payload = comment_text.split(':', 1)[1].strip().rstrip('.')
                pattern_match = re.search('CL=(CL[:_][0-9]+)', payload)
                if pattern_match:
                    cl_code = pattern_match.group(1).replace('_', ':')
                    payload = re.sub(';?\\s*CL=CL[:_][0-9]+.*$', '', payload).strip()
                cell_type = payload
        records.append(CellLineRecord(code=code, name=name, synonyms=dedup_preserve_order(synonym_texts), taxids=taxids, category=str(source_record.get('CA', '')).strip(), parents=dedup_preserve_order(parents), diseases=diseases, age=str(source_record.get('AG', '')).strip() if str(source_record.get('AG', '')).strip() != 'Age unspecified' else '', sex=str(source_record.get('SX', '')).strip() if str(source_record.get('SX', '')).strip() != 'Sex unspecified' else '', ethnicity=ethnicity, localization=localization, biopsy_type=biopsy_type, biopsy_site=biopsy_site, uberon_code=uberon_code, cell_type=cell_type, cl_code=cl_code))
    with path.open('r', encoding='utf-8', errors='replace') as input_stream:
        for raw in input_stream:
            line = raw.rstrip('\n')
            if line == '//':
                flush(block)
                block = []
            else:
                block.append(line)
        flush(block)
    return CellosaurusIndex(records)

@dataclass
class MapResult:
    field: str
    original: str
    accepted: bool
    method: str
    name: str
    code: str
    cosine: float = math.nan
    bond_prob: float = math.nan
    margin: float = math.nan
    lexical: float = math.nan
    reason: str = ''
    preserve_original: bool = False
    context_required: bool = False

class BondNormalizer:

    #initialize biological matching
    def __init__(self, ontologies: Dict[str, BondOntology], cellosaurus: CellosaurusIndex):
        self.ontologies = ontologies
        self.cellosaurus = cellosaurus
        self.embedder = None
        self.reranker = None
        self.alias_embeddings = {}
        self.cello_embeddings = None

    #load matching models
    def _load_models(self):
        if self.embedder is None:
            self.embedder = SentenceTransformer(BOND_EMBED_MODEL, device=BOND_DEVICE, **{'revision': BOND_EMBED_REVISION} if BOND_EMBED_REVISION else {})
            self.reranker = CrossEncoder(BOND_RERANK_MODEL, device=BOND_DEVICE, **{'revision': BOND_RERANK_REVISION} if BOND_RERANK_REVISION else {})

    #locate cached alias embeddings
    def _embed_cache_path(self, name: str, alias_texts: Sequence[str]) -> Path:
        key = hashlib.sha1((name + str(len(alias_texts)) + '|' + BOND_EMBED_MODEL).encode()).hexdigest()[:16]
        return CACHE_DIR / f'bond_{name}_{key}.npy'

    #encode ontology aliases
    def _alias_emb(self, name: str, alias_texts: Sequence[str]):
        self._load_models()
        if name in self.alias_embeddings:
            return self.alias_embeddings[name]
        if not alias_texts:
            raise ValueError('Empty ontology alias list: ' + name)
        values_array = self.embedder.encode(list(alias_texts), batch_size=BOND_EMBED_BATCH, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True).astype(numpy.float16)
        self.alias_embeddings[name] = values_array
        return values_array

    @staticmethod
    #find nearest alias embeddings
    def _cosine_topk(query: numpy.ndarray, corpus: numpy.ndarray, neighbor_count: int):
        device = BOND_DEVICE
        query_tensor = torch.as_tensor(query, dtype=torch.float32, device=device)
        neighbor_count = min(neighbor_count, corpus.shape[0])
        best_scores = torch.full((query_tensor.shape[0], neighbor_count), -float('inf'), dtype=torch.float32, device=device)
        best_indices = torch.full((query_tensor.shape[0], neighbor_count), -1, dtype=torch.long, device=device)
        for start in range(0, corpus.shape[0], BOND_CORPUS_CHUNK):
            end = min(start + BOND_CORPUS_CHUNK, corpus.shape[0])
            corpus_tensor = torch.as_tensor(numpy.asarray(corpus[start:end], dtype=numpy.float32), device=device)
            similarities = query_tensor @ corpus_tensor.T
            chunk_limit = min(neighbor_count, similarities.shape[1])
            chunk_neighbors = torch.topk(similarities, k=chunk_limit, dim=1)
            chunk_scores = chunk_neighbors[0]
            chunk_indices = chunk_neighbors[1]
            del chunk_neighbors
            chunk_indices += start
            merged_scores = torch.cat([best_scores, chunk_scores], dim=1)
            merged_indices = torch.cat([best_indices, chunk_indices], dim=1)
            overall_neighbors = torch.topk(merged_scores, k=neighbor_count, dim=1)
            best_scores = overall_neighbors[0]
            order = overall_neighbors[1]
            del overall_neighbors
            best_indices = torch.gather(merged_indices, 1, order)
            del corpus_tensor, similarities, chunk_scores, chunk_indices, merged_scores, merged_indices
            if device.startswith('cuda'):
                torch.cuda.empty_cache()
        return (best_scores.cpu().numpy(), best_indices.cpu().numpy())

    #calculate raw model scores
    def _raw_logits(self, pairs):
        identity = torch.nn.Identity()
        try:
            model_score = self.reranker.predict(pairs, batch_size=BOND_RERANK_BATCH, show_progress_bar=False, activation_fn=identity)
        except TypeError:
            try:
                model_score = self.reranker.predict(pairs, batch_size=BOND_RERANK_BATCH, show_progress_bar=False, activation_fct=identity)
            except TypeError:
                model_score = self.reranker.predict(pairs, batch_size=BOND_RERANK_BATCH, show_progress_bar=False)
        model_score = numpy.asarray(model_score).reshape(-1).astype(float)
        finite = model_score[numpy.isfinite(model_score)]
        if finite.size and numpy.all((finite >= 0) & (finite <= 1)):
            model_score = numpy.log(numpy.clip(model_score, 1e-07, 1 - 1e-07) / numpy.clip(1 - model_score, 1e-07, 1))
        return model_score

    @staticmethod
    #convert logits to probabilities
    def _sigmoid(model_score: float) -> float:
        model_score = max(-50.0, min(50.0, float(model_score)))
        return 1.0 / (1.0 + math.exp(-model_score))

    @staticmethod
    #check matching thresholds
    def _accept(field: str, probability: float, margin: float, cosine: float, lexical: float):
        thresholds = {'cell_type': (0.82, 0.8, 0.985, 0.02), 'organ': (0.84, 0.86, 0.985, 0.03), 'biopsy_site': (0.84, 0.86, 0.985, 0.03), 'disease': (0.86, 0.88, 0.99, 0.04), 'cell_line': (0.965, 0.92, 0.995, 0.06)}
        field_thresholds = thresholds[field]
        minimum_lexical_score = field_thresholds[0]
        minimum_cosine_score = field_thresholds[1]
        minimum_probability = field_thresholds[2]
        minimum_margin = field_thresholds[3]
        if lexical >= 0.985 and probability >= 0.9 and (cosine >= 0.65):
            return (True, 'near_exact')
        if lexical >= minimum_lexical_score and cosine >= minimum_cosine_score and (probability >= minimum_probability) and (margin >= minimum_margin):
            return (True, 'bond_cosine_concordant')
        return (False, 'normalization_threshold')

    #describe ontology candidate
    def _candidate_text_onto(self, ontology_concept: Concept) -> str:
        exact = [reference_synonym.text for reference_synonym in ontology_concept.synonyms if reference_synonym.scope == 'EXACT'][:25]
        other = [reference_synonym.text for reference_synonym in ontology_concept.synonyms if reference_synonym.scope != 'EXACT'][:8]
        description_parts = [f'label: {ontology_concept.label}']
        if exact:
            description_parts.append('exact synonyms: ' + ' | '.join(exact))
        if other:
            description_parts.append('other synonyms: ' + ' | '.join(other))
        if ontology_concept.definition:
            description_parts.append('definition: ' + ontology_concept.definition[:500])
        return '; '.join(description_parts)

    #describe cell line candidate
    def _candidate_text_cello(self, cell_record: CellLineRecord) -> str:
        diseases = [disease_record[2] for disease_record in cell_record.diseases if len(disease_record) >= 3 and disease_record[2]][:10]
        description_parts = [f'label: {cell_record.name}', f"synonyms: {' | '.join(cell_record.synonyms[:25])}", 'species: Homo sapiens']
        if cell_record.category:
            description_parts.append(f'category: {cell_record.category}')
        if diseases:
            description_parts.append('disease: ' + ' | '.join(diseases))
        if cell_record.biopsy_site:
            description_parts.append(f'derived site: {cell_record.biopsy_site}')
        if cell_record.cell_type:
            description_parts.append(f'cell type: {cell_record.cell_type}')
        return '; '.join(description_parts)

    #normalize distinct field values
    def normalize_values(self, field: str, values: Iterable[str]) -> Dict[str, MapResult]:
        values = list(dict.fromkeys((norm_space(annotation_value) for annotation_value in values if norm_space(annotation_value))))
        results: Dict[str, MapResult] = {}
        unresolved: List[str] = []
        if field == 'cell_line':
            for annotation_value in values:
                if is_unknown(annotation_value):
                    results[annotation_value] = MapResult(field, annotation_value, False, 'placeholder', 'unknown', 'unknown')
                    continue
                exact_match_result = self.cellosaurus.exact_match(annotation_value)
                if exact_match_result:
                    unused_value = exact_match_result[0]
                    source_record = exact_match_result[1]
                    method = exact_match_result[2]
                    if method == 'exact_name':
                        results[annotation_value] = MapResult(field, annotation_value, True, 'exact_name', source_record.name, source_record.code, 1, 1, 1, 1)
                        continue
                    if safe_exact_synonym(field, annotation_value, source_record.name):
                        results[annotation_value] = MapResult(field, annotation_value, True, 'exact_synonym_safe', source_record.name, source_record.code, 1, 1, 1, lexical_score(annotation_value, source_record.name), preserve_original=False)
                        continue
                    results[annotation_value] = MapResult(field, annotation_value, False, 'context_required_synonym', annotation_value, 'unknown', reason='unsafe_or_short_exact_synonym', context_required=True)
                    continue
                if is_short_or_acronym(annotation_value):
                    results[annotation_value] = MapResult(field, annotation_value, False, 'context_required_short_alias', annotation_value, 'unknown', reason='short_alias_requires_context', context_required=True)
                else:
                    unresolved.append(annotation_value)
            if unresolved and ENABLE_BOND:
                self._load_models()
                alias_embeddings = self._alias_emb('cellosaurus_human', self.cellosaurus.alias_texts)
                self._bond_batch_cell_line(unresolved, alias_embeddings, results)
            elif unresolved:
                for annotation_value in unresolved:
                    results[annotation_value] = MapResult(field, annotation_value, False, 'unresolved', annotation_value, 'unknown')
            return results
        field_ontology = self.ontologies[field]
        for annotation_value in values:
            if is_unknown(annotation_value):
                results[annotation_value] = MapResult(field, annotation_value, False, 'placeholder', 'unknown', 'unknown')
                continue
            if field == 'disease' and explicit_healthy(annotation_value):
                results[annotation_value] = MapResult(field, annotation_value, True, 'healthy_rule', 'healthy', 'unknown', 1, 1, 1, 1)
                continue
            exact_match_result = field_ontology.exact_match(annotation_value)
            if exact_match_result:
                unused_value = exact_match_result[0]
                ontology_concept = exact_match_result[1]
                method = exact_match_result[2]
                if method == 'exact_name':
                    results[annotation_value] = MapResult(field, annotation_value, True, 'exact_name', ontology_concept.label, ontology_concept.code, 1, 1, 1, 1)
                    continue
                lex_to_label = lexical_score(annotation_value, ontology_concept.label)
                shared = informative_tokens(annotation_value) & informative_tokens(ontology_concept.label)
                semantic_disconnect = field == 'disease' and lex_to_label < 0.45 and (not shared)
                if safe_exact_synonym(field, annotation_value, ontology_concept.label) and (not semantic_disconnect):
                    results[annotation_value] = MapResult(field, annotation_value, True, 'exact_synonym_safe', ontology_concept.label, ontology_concept.code, 1, 1, 1, lex_to_label, preserve_original=granularity_loss_risk(annotation_value, ontology_concept.label))
                    continue
                if is_short_or_acronym(annotation_value):
                    results[annotation_value] = MapResult(field, annotation_value, False, 'context_required_synonym', annotation_value, 'unknown', reason='unsafe_or_short_exact_synonym', context_required=True)
                    continue
                unresolved.append(annotation_value)
                continue
            obsolete = field_ontology.obsolete_match(annotation_value)
            if obsolete:
                unused_value = obsolete[0]
                ontology_concept = obsolete[1]
                if not is_short_or_acronym(annotation_value) and (not qualifier_conflict(annotation_value, ontology_concept.label)):
                    results[annotation_value] = MapResult(field, annotation_value, True, 'official_obsolete_replacement', ontology_concept.label, ontology_concept.code, 1, 1, 1, lexical_score(annotation_value, ontology_concept.label), preserve_original=granularity_loss_risk(annotation_value, ontology_concept.label))
                    continue
            if is_short_or_acronym(annotation_value):
                results[annotation_value] = MapResult(field, annotation_value, False, 'context_required_short_alias', annotation_value, 'unknown', reason='short_alias_requires_context', context_required=True)
                continue
            unresolved.append(annotation_value)
        if unresolved and ENABLE_BOND:
            self._load_models()
            alias_embeddings = self._alias_emb(field_ontology.name, field_ontology.alias_texts)
            self._bond_batch_ontology(field, unresolved, field_ontology, alias_embeddings, results)
        else:
            for annotation_value in unresolved:
                results[annotation_value] = MapResult(field, annotation_value, False, 'unresolved', annotation_value, 'unknown')
        return results

    #rank candidate ontology terms
    def _bond_batch_ontology(self, field, unresolved, field_ontology, alias_embeddings, results):
        for start in range(0, len(unresolved), BOND_QUERY_BATCH):
            batch = unresolved[start:start + BOND_QUERY_BATCH]
            query_texts = [f'{field}: {strip_cello_mark(annotation_value)}; organism: Homo sapiens' for annotation_value in batch]
            query_embeddings = self.embedder.encode(query_texts, batch_size=BOND_EMBED_BATCH, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
            nearest_aliases = self._cosine_topk(query_embeddings, alias_embeddings, BOND_ALIAS_TOPK)
            scores = nearest_aliases[0]
            nearest_indices = nearest_aliases[1]
            pairs = []
            slices = []
            candidate_groups = []
            for batch_index, annotation_value in enumerate(batch):
                best = {}
                #group alias hits by concept
                for similarity_score, alias_index_value in zip(scores[batch_index], nearest_indices[batch_index]):
                    if alias_index_value < 0:
                        continue
                    concept_index = field_ontology.alias_to_concept[int(alias_index_value)]
                    if concept_index not in best or float(similarity_score) > best[concept_index][0]:
                        best[concept_index] = (float(similarity_score), field_ontology.alias_texts[int(alias_index_value)])
                ranked_candidates = sorted([(concept_index, similarity_score, alias_text) for concept_index, (similarity_score, alias_text) in best.items()], key=lambda candidate_record: candidate_record[1], reverse=True)[:BOND_CANDIDATE_TOPK]
                pair_start = len(pairs)
                for concept_index, similarity_score, alias_text in ranked_candidates:
                    pairs.append((query_texts[batch_index], self._candidate_text_onto(field_ontology.concepts[concept_index])))
                slices.append((pair_start, len(pairs)))
                candidate_groups.append(ranked_candidates)
            logits = self._raw_logits(pairs) if pairs else numpy.array([], dtype=float)
            for annotation_value, (pair_start, pair_end), ranked_candidates in zip(batch, slices, candidate_groups):
                if pair_end <= pair_start:
                    results[annotation_value] = MapResult(field, annotation_value, False, 'bond_rejected', annotation_value, 'unknown', reason='no_candidate')
                    continue
                batch_logits = logits[pair_start:pair_end]
                order = numpy.argsort(-batch_logits)
                best_index = int(order[0])
                best_candidate = ranked_candidates[best_index]
                concept_index = best_candidate[0]
                cosine_score = best_candidate[1]
                unused_value = best_candidate[2]
                ontology_concept = field_ontology.concepts[concept_index]
                best_probability = self._sigmoid(batch_logits[best_index])
                runner_up_probability = self._sigmoid(batch_logits[int(order[1])]) if len(order) > 1 else 0.0
                margin = best_probability - runner_up_probability
                lexical_similarity = max([lexical_score(annotation_value, ontology_concept.label)] + [lexical_score(annotation_value, reference_synonym.text) for reference_synonym in ontology_concept.synonyms[:50]])
                match_decision = self._accept(field, best_probability, margin, cosine_score, lexical_similarity)
                accepted_match = match_decision[0]
                reason = match_decision[1]
                if accepted_match and qualifier_conflict(annotation_value, ontology_concept.label):
                    accepted_match = False
                    reason = 'qualifier_conflict'
                if accepted_match and candidate_adds_unjustified_specificity(annotation_value, ontology_concept.label):
                    accepted_match = False
                    reason = 'added_specificity_guard'
                if accepted_match and field in {'disease', 'organ', 'biopsy_site'} and granularity_loss_risk(annotation_value, ontology_concept.label):
                    accepted_match = False
                    reason = 'granularity_guard'
                results[annotation_value] = MapResult(field, annotation_value, accepted_match, 'bond_normalization' if accepted_match else 'bond_rejected', ontology_concept.label if accepted_match else annotation_value, ontology_concept.code if accepted_match else 'unknown', cosine_score, best_probability, margin, lexical_similarity, '' if accepted_match else reason, preserve_original=False)

    #rank candidate cell lines
    def _bond_batch_cell_line(self, unresolved, alias_embeddings, results):
        field = 'cell_line'
        for start in range(0, len(unresolved), BOND_QUERY_BATCH):
            batch = unresolved[start:start + BOND_QUERY_BATCH]
            query_texts = [f'cell line: {annotation_value}; organism: Homo sapiens' for annotation_value in batch]
            query_embeddings = self.embedder.encode(query_texts, batch_size=BOND_EMBED_BATCH, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
            nearest_aliases = self._cosine_topk(query_embeddings, alias_embeddings, BOND_ALIAS_TOPK)
            scores = nearest_aliases[0]
            nearest_indices = nearest_aliases[1]
            pairs = []
            slices = []
            candidate_groups = []
            for batch_index, annotation_value in enumerate(batch):
                best = {}
                for similarity_score, alias_index_value in zip(scores[batch_index], nearest_indices[batch_index]):
                    if alias_index_value < 0:
                        continue
                    record_index = self.cellosaurus.alias_to_record[int(alias_index_value)]
                    if record_index not in best or float(similarity_score) > best[record_index][0]:
                        best[record_index] = (float(similarity_score), self.cellosaurus.alias_texts[int(alias_index_value)])
                ranked_candidates = sorted([(record_index, similarity_score, alias_text) for record_index, (similarity_score, alias_text) in best.items()], key=lambda candidate_record: candidate_record[1], reverse=True)[:BOND_CANDIDATE_TOPK]
                pair_start = len(pairs)
                for record_index, similarity_score, alias_text in ranked_candidates:
                    pairs.append((query_texts[batch_index], self._candidate_text_cello(self.cellosaurus.records[record_index])))
                slices.append((pair_start, len(pairs)))
                candidate_groups.append(ranked_candidates)
            logits = self._raw_logits(pairs) if pairs else numpy.array([], dtype=float)
            for annotation_value, (pair_start, pair_end), ranked_candidates in zip(batch, slices, candidate_groups):
                if pair_end <= pair_start:
                    results[annotation_value] = MapResult(field, annotation_value, False, 'bond_rejected', annotation_value, 'unknown', reason='no_candidate')
                    continue
                batch_logits = logits[pair_start:pair_end]
                order = numpy.argsort(-batch_logits)
                best_index = int(order[0])
                best_candidate = ranked_candidates[best_index]
                record_index = best_candidate[0]
                cosine_score = best_candidate[1]
                unused_value = best_candidate[2]
                source_record = self.cellosaurus.records[record_index]
                best_probability = self._sigmoid(batch_logits[best_index])
                runner_up_probability = self._sigmoid(batch_logits[int(order[1])]) if len(order) > 1 else 0.0
                margin = best_probability - runner_up_probability
                lexical_similarity = max([lexical_score(annotation_value, source_record.name)] + [lexical_score(annotation_value, reference_synonym) for reference_synonym in source_record.synonyms[:50]])
                match_decision = self._accept(field, best_probability, margin, cosine_score, lexical_similarity)
                accepted_match = match_decision[0]
                reason = match_decision[1]
                if accepted_match and qualifier_conflict(annotation_value, source_record.name):
                    accepted_match = False
                    reason = 'qualifier_conflict'
                if accepted_match and candidate_adds_unjustified_specificity(annotation_value, source_record.name):
                    accepted_match = False
                    reason = 'added_specificity_guard'
                if accepted_match and granularity_loss_risk(annotation_value, source_record.name):
                    accepted_match = False
                    reason = 'cell_line_granularity_guard'
                results[annotation_value] = MapResult(field, annotation_value, accepted_match, 'bond_normalization' if accepted_match else 'bond_rejected', source_record.name if accepted_match else annotation_value, source_record.code if accepted_match else 'unknown', cosine_score, best_probability, margin, lexical_similarity, '' if accepted_match else reason)

    #retrieve candidate ontology terms
    def retrieve_ontology_candidates(self, field: str, query_text: str, candidate_limit: int=12) -> List[Tuple[Concept, float]]:
        field_ontology = self.ontologies[field]
        self._load_models()
        alias_embeddings = self._alias_emb(field_ontology.name, field_ontology.alias_texts)
        query_texts = [f'{field}: {query_text}; organism: Homo sapiens']
        query_embeddings = self.embedder.encode(query_texts, batch_size=1, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
        nearest_aliases = self._cosine_topk(query_embeddings, alias_embeddings, max(BOND_ALIAS_TOPK, candidate_limit * 8))
        scores = nearest_aliases[0]
        nearest_indices = nearest_aliases[1]
        best = {}
        for similarity_score, alias_index_value in zip(scores[0], nearest_indices[0]):
            if alias_index_value < 0:
                continue
            concept_index = field_ontology.alias_to_concept[int(alias_index_value)]
            if concept_index not in best or float(similarity_score) > best[concept_index]:
                best[concept_index] = float(similarity_score)
        ranked = sorted(best.items(), key=lambda input_value: input_value[1], reverse=True)[:candidate_limit]
        return [(field_ontology.concepts[concept_index], similarity_score) for concept_index, similarity_score in ranked]

    #rerank candidates using context
    def rerank_context_candidates(self, field: str, mention: str, context: str, candidates: Sequence[Tuple[str, str, str]]) -> Optional[Tuple[str, str, float, float]]:
        if not candidates:
            return None
        self._load_models()
        query = f'{field}: {mention}; organism: Homo sapiens; context: {context[:1800]}'
        pairs = [(query, candidate_description) for unused_value, unused_value, candidate_description in candidates]
        logits = self._raw_logits(pairs)
        order = numpy.argsort(-logits)
        best_index = int(order[0])
        best_probability = self._sigmoid(logits[best_index])
        runner_up_probability = self._sigmoid(logits[int(order[1])]) if len(order) > 1 else 0.0
        margin = best_probability - runner_up_probability if len(order) > 1 else best_probability
        minimum_probability = 0.997 if field == 'cell_line' else 0.99
        minimum_margin = 0.08 if len(order) > 1 else 0.0
        if best_probability < minimum_probability or margin < minimum_margin:
            return None
        best_candidate = candidates[best_index]
        code = best_candidate[0]
        label = best_candidate[1]
        unused_value = best_candidate[2]
        return (code, label, best_probability, margin)

#check exact ontology correspondence
def safe_ontology_exact(field_ontology: BondOntology, field: str, value: str):
    exact_match_result = field_ontology.exact_match(value)
    if exact_match_result:
        concept_position = exact_match_result[0]
        ontology_concept = exact_match_result[1]
        method = exact_match_result[2]
        if method == 'exact_name':
            return (concept_position, ontology_concept, method)
        if not safe_exact_synonym(field, value, ontology_concept.label):
            return None
        if field == 'disease':
            lexical_similarity = lexical_score(value, ontology_concept.label)
            shared = informative_tokens(value) & informative_tokens(ontology_concept.label)
            if lexical_similarity < 0.45 and (not shared):
                return None
        return (concept_position, ontology_concept, 'exact_synonym_safe')
    obsolete_match_result = field_ontology.obsolete_match(value)
    if obsolete_match_result and (not is_short_or_acronym(value)):
        code = obsolete_match_result[0]
        ontology_concept = obsolete_match_result[1]
        if not qualifier_conflict(value, ontology_concept.label):
            return (field_ontology.code_to_idx[code], ontology_concept, 'official_obsolete_replacement')
    return None

#index nonhuman cell aliases
def attach_nonhuman_cellosaurus_aliases(cello: CellosaurusIndex, path: Path) -> CellosaurusIndex:
    nonhuman = set()
    block = []
    with path.open('r', encoding='utf-8', errors='replace') as input_stream:
        for raw in input_stream:
            line = raw.rstrip('\n')
            if line == '//':
                if block:
                    taxids = []
                    names = []
                    for alias_or_line in block:
                        if alias_or_line.startswith('OX   '):
                            taxids += re.findall('NCBI_TaxID=(\\d+)', alias_or_line)
                        elif alias_or_line.startswith('ID   '):
                            names.append(alias_or_line[5:].strip())
                        elif alias_or_line.startswith('SY   '):
                            names += [synonym_text.strip() for synonym_text in alias_or_line[5:].split(';') if synonym_text.strip()]
                    if taxids and '9606' not in taxids:
                        nonhuman.update((norm_cell_line(alias_or_line) for alias_or_line in names if norm_cell_line(alias_or_line)))
                block = []
            else:
                block.append(line)
    human_aliases = set(cello.name_index) | set(cello.syn_index)
    cello.nonhuman_only_aliases = nonhuman - human_aliases
    print(f'[parse] Cellosaurus non-human-only aliases blocked: {len(cello.nonhuman_only_aliases)}', flush=True)
    return cello

#find candidate cell lines
def cello_candidate_indices(cello: CellosaurusIndex, value: str) -> List[int]:
    lookup_key = norm_cell_line(value)
    return sorted(set(cello.name_index.get(lookup_key, [])) | set(cello.syn_index.get(lookup_key, [])))

#check cell line identity
def cello_identity_is_globally_safe(cello: CellosaurusIndex, value: str, row_indices: int) -> bool:
    candidates = cello_candidate_indices(cello, value)
    if len(candidates) != 1 or candidates[0] != row_indices:
        return False
    if is_short_or_acronym(value) or len(compact_alias(value)) <= 4:
        return False
    return True

class SpeciesAwareBondNormalizer(BondNormalizer):

    #normalize distinct field values
    def normalize_values(self, field: str, values: Iterable[str]) -> Dict[str, MapResult]:
        if field != 'cell_line':
            return super().normalize_values(field, values)
        values = list(dict.fromkeys((norm_space(annotation_value) for annotation_value in values if norm_space(annotation_value))))
        results: Dict[str, MapResult] = {}
        unresolved = []
        for annotation_value in values:
            if is_unknown(annotation_value):
                results[annotation_value] = MapResult(field, annotation_value, False, 'placeholder', 'unknown', 'unknown')
                continue
            if norm_cell_line(annotation_value) in getattr(self.cellosaurus, 'nonhuman_only_aliases', set()):
                results[annotation_value] = MapResult(field, annotation_value, False, 'nonhuman_cellosaurus_conflict', annotation_value, 'unknown', reason='exact Cellosaurus alias/name exists only in non-human records')
                continue
            candidates = cello_candidate_indices(self.cellosaurus, annotation_value)
            if len(candidates) == 1:
                record_index = candidates[0]
                source_record = self.cellosaurus.records[record_index]
                names = sorted(set(self.cellosaurus.name_index.get(norm_cell_line(annotation_value), [])))
                method = 'exact_name' if record_index in names else 'exact_synonym'
                if cello_identity_is_globally_safe(self.cellosaurus, annotation_value, record_index):
                    if method == 'exact_name' or safe_exact_synonym(field, annotation_value, source_record.name):
                        results[annotation_value] = MapResult(field, annotation_value, True, 'exact_name' if method == 'exact_name' else 'exact_synonym_safe', source_record.name, source_record.code, 1, 1, 1, lexical_score(annotation_value, source_record.name))
                        continue
                results[annotation_value] = MapResult(field, annotation_value, False, 'context_required_cellosaurus_alias', annotation_value, 'unknown', reason='short_or_collision_prone_cell_line_identity', context_required=True)
                continue
            if len(candidates) > 1 or is_short_or_acronym(annotation_value):
                results[annotation_value] = MapResult(field, annotation_value, False, 'context_required_cellosaurus_alias', annotation_value, 'unknown', reason='ambiguous_cellosaurus_alias', context_required=True)
                continue
            unresolved.append(annotation_value)
        if unresolved and ENABLE_BOND:
            self._load_models()
            alias_embeddings = self._alias_emb('cellosaurus_human', self.cellosaurus.alias_texts)
            self._bond_batch_cell_line(unresolved, alias_embeddings, results)
        else:
            for annotation_value in unresolved:
                results[annotation_value] = MapResult(field, annotation_value, False, 'unresolved', annotation_value, 'unknown')
        return results

    #check broader ontology matches
    def _bond_batch_ontology(self, field, unresolved, field_ontology, alias_embeddings, results):
        super()._bond_batch_ontology(field, unresolved, field_ontology, alias_embeddings, results)
        if field == 'cell_type':
            for annotation_value in unresolved:
                mapping_result = results.get(annotation_value)
                if mapping_result and mapping_result.accepted and granularity_loss_risk(annotation_value, mapping_result.name):
                    mapping_result.preserve_original = True
                    mapping_result.method = 'bond_broader_code_preserve_text'

#read human anatomy identifiers
def _human_view_uberon_ids(path: Path) -> Set[str]:
    ids = set()
    if not path.exists():
        return ids
    with path.open('r', encoding='utf-8', errors='replace') as input_stream:
        for line in input_stream:
            if line.startswith('id: UBERON:'):
                ids.add(line[4:].strip())
    return ids

#filter anatomy by species
def apply_uberon_owl_taxon_filter(uberon: BondOntology, owl_path: Path, human_taxa: Set[str]) -> BondOntology:
    from rdflib import BNode, Graph, OWL, RDFS, URIRef
    from rdflib.collection import Collection
    human_view = _human_view_uberon_ids(RESOURCE_PATHS.get('uberon_human_obo', Path('/nonexistent')))
    if len(human_view) >= 1000:
        kept = [ontology_concept for ontology_concept in uberon.concepts if ontology_concept.code in human_view]
        print(f'[parse] UBERON human-view retained: {len(kept)}/{len(uberon.concepts)}', flush=True)
        return BondOntology(uberon.name, kept, uberon.obsolete_replacements, uberon.obsolete_aliases)
    try:
        graph = Graph()
        graph.parse(str(owl_path))
    except Exception as ontology_read_error:
        print(f'[warn] unable to parse UBERON OWL taxon constraints: {ontology_read_error}', flush=True)
        return uberon
    only_pred = URIRef('http://purl.obolibrary.org/obo/RO_0002160')
    never_pred = URIRef('http://purl.obolibrary.org/obo/RO_0002161')
    in_taxon_pred = URIRef('http://purl.obolibrary.org/obo/RO_0002162')

    #collect nested species restrictions
    def collect_expr(expression_value, only: Set[str], never: Set[str], seen: Set[object]):
        if expression_value in seen:
            return
        seen.add(expression_value)
        if isinstance(expression_value, BNode):
            ontology_property = graph.value(expression_value, OWL.onProperty)
            filler = graph.value(expression_value, OWL.someValuesFrom) or graph.value(expression_value, OWL.allValuesFrom) or graph.value(expression_value, OWL.hasValue)
            curie = iri_to_curie(filler) if filler else None
            if curie:
                if ontology_property in {only_pred, in_taxon_pred}:
                    only.add(curie)
                elif ontology_property == never_pred:
                    never.add(curie)
            for predicate in (OWL.intersectionOf, OWL.unionOf):
                list_node = graph.value(expression_value, predicate)
                if list_node:
                    try:
                        for member in Collection(graph, list_node):
                            collect_expr(member, only, never, seen)
                    except Exception:
                        pass
            for child in graph.objects(expression_value, RDFS.subClassOf):
                collect_expr(child, only, never, seen)
    direct: Dict[str, Tuple[Set[str], Set[str]]] = {}
    for code in uberon.code_to_idx:
        subject_value = URIRef('http://purl.obolibrary.org/obo/' + code.replace(':', '_'))
        only = set()
        never = set()
        for predicate, bucket in ((only_pred, only), (in_taxon_pred, only), (never_pred, never)):
            for obj in graph.objects(subject_value, predicate):
                curie = iri_to_curie(obj)
                if curie:
                    bucket.add(curie)
        seen = set()
        for expression_value in list(graph.objects(subject_value, RDFS.subClassOf)) + list(graph.objects(subject_value, OWL.equivalentClass)):
            collect_expr(expression_value, only, never, seen)
        direct[code] = (only, never)
    cache: Dict[str, Tuple[Set[str], Set[str]]] = {}

    #collect inherited species constraints
    def inherited(code: str, visiting=None):
        if code in cache:
            return cache[code]
        visiting = set() if visiting is None else set(visiting)
        if code in visiting:
            return (set(), set())
        visiting.add(code)
        direct_constraints = tuple(map(set, direct.get(code, (set(), set()))))
        only = direct_constraints[0]
        never = direct_constraints[1]
        for parent in uberon.is_a.get(code, ()):
            if parent in uberon.code_to_idx:
                parent_constraints = inherited(parent, visiting)
                inherited_allowed_taxa = parent_constraints[0]
                inherited_excluded_taxa = parent_constraints[1]
                only.update(inherited_allowed_taxa)
                never.update(inherited_excluded_taxa)
        cache[code] = (only, never)
        return (only, never)
    excluded = set()
    for code in uberon.code_to_idx:
        taxon_constraints = inherited(code)
        only = taxon_constraints[0]
        never = taxon_constraints[1]
        if any((taxon_code in human_taxa for taxon_code in never)):
            excluded.add(code)
            continue
        if only and (not any((taxon_code in human_taxa for taxon_code in only))):
            excluded.add(code)
    concepts = [ontology_concept for ontology_concept in uberon.concepts if ontology_concept.code not in excluded]
    print(f'[parse] UBERON OWL taxon fallback excluded: {len(excluded)}', flush=True)
    return BondOntology(uberon.name, concepts, uberon.obsolete_replacements, uberon.obsolete_aliases)
GENERIC_ONTOLOGY_LABELS = {'disease', 'cancer', 'neoplasm', 'organ', 'organ system', 'tissue', 'anatomical entity', 'anatomical structure', 'material anatomical entity', 'cell', 'native cell', 'cellular organism'}

#detect unsupported field detail
def _field_added_specificity(field: str, source: str, target: str) -> bool:
    source_field = informative_tokens(source)
    target_tokens = informative_tokens(target)
    added = set(target_tokens - source_field)
    if field in {'organ', 'biopsy_site'}:
        added -= {'gland', 'organ', 'tissue', 'region', 'body', 'wall', 'system'}
    if field == 'cell_type':
        added -= {'cell', 'cells'}
    if not added:
        return False
    if field == 'disease':
        return candidate_adds_unjustified_specificity(source, target)
    if len(source_field) <= 1:
        return True
    return len(added) >= 2 and lexical_score(source, target) < 0.93

#detect generic candidates
def _generic_candidate(source: str, target: str) -> bool:
    target_label_text = norm_text(target)
    source_label = norm_text(source)
    return target_label_text in GENERIC_ONTOLOGY_LABELS and source_label != target_label_text

#check broader ontology code
def _safe_broader_code_only(field: str, source: str, target: str, probability: float, cosine: float, lexical: float) -> bool:
    if _generic_candidate(source, target):
        return False
    if qualifier_conflict(source, target) or _field_added_specificity(field, source, target):
        return False
    if not granularity_loss_risk(source, target):
        return False
    return lexical >= 0.74 and probability >= 0.985 and (cosine >= 0.62)

class SpecificityAwareBondNormalizer(SpeciesAwareBondNormalizer):

    #initialize candidate tracking
    def __init__(self, ontologies: Dict[str, BondOntology], cellosaurus: CellosaurusIndex):
        super().__init__(ontologies, cellosaurus)
        self.gray_candidates: Dict[Tuple[str, str], List[dict]] = {}

    @staticmethod
    #check field matching thresholds
    def _accept(field: str, probability: float, margin: float, cosine: float, lexical: float):
        if field == 'cell_line':
            if lexical >= 0.985 and probability >= 0.95 and (cosine >= 0.72):
                return (True, 'near_exact')
            if lexical >= 0.965 and cosine >= 0.92 and (probability >= 0.995) and (margin >= 0.05):
                return (True, 'bond_cosine_concordant')
            return (False, 'normalization_threshold')
        if lexical >= 0.965 and probability >= 0.88 and (cosine >= 0.55):
            return (True, 'near_exact')
        if field == 'cell_type':
            if lexical >= 0.88 and probability >= 0.965 and (cosine >= 0.66):
                return (True, 'strong_lexical_bond')
            if lexical >= 0.8 and probability >= 0.992 and (cosine >= 0.74) and (margin >= 0.005):
                return (True, 'strong_bond')
        elif field in {'organ', 'biopsy_site'}:
            if lexical >= 0.9 and probability >= 0.965 and (cosine >= 0.66):
                return (True, 'strong_lexical_bond')
            if lexical >= 0.82 and probability >= 0.992 and (cosine >= 0.76) and (margin >= 0.008):
                return (True, 'strong_bond')
        elif field == 'disease':
            if lexical >= 0.92 and probability >= 0.975 and (cosine >= 0.68):
                return (True, 'strong_lexical_bond')
            if lexical >= 0.84 and probability >= 0.995 and (cosine >= 0.78) and (margin >= 0.01):
                return (True, 'strong_bond')
        return (False, 'normalization_threshold')

    #evaluate ranked ontology candidates
    def _bond_batch_ontology(self, field, unresolved, field_ontology, alias_embeddings, results):
        for start in range(0, len(unresolved), BOND_QUERY_BATCH):
            batch = unresolved[start:start + BOND_QUERY_BATCH]
            query_texts = [f'{field}: {strip_cello_mark(annotation_value)}; organism: Homo sapiens' for annotation_value in batch]
            query_embeddings = self.embedder.encode(query_texts, batch_size=BOND_EMBED_BATCH, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
            nearest_aliases = self._cosine_topk(query_embeddings, alias_embeddings, BOND_ALIAS_TOPK)
            scores = nearest_aliases[0]
            nearest_indices = nearest_aliases[1]
            pairs = []
            slices = []
            candidate_groups = []
            for batch_index, annotation_value in enumerate(batch):
                best = {}
                for similarity_score, alias_index_value in zip(scores[batch_index], nearest_indices[batch_index]):
                    if alias_index_value < 0:
                        continue
                    concept_index = field_ontology.alias_to_concept[int(alias_index_value)]
                    if concept_index not in best or float(similarity_score) > best[concept_index][0]:
                        best[concept_index] = (float(similarity_score), field_ontology.alias_texts[int(alias_index_value)])
                ranked_candidates = sorted([(concept_index, similarity_score, alias_text) for concept_index, (similarity_score, alias_text) in best.items()], key=lambda candidate_record: candidate_record[1], reverse=True)[:BOND_CANDIDATE_TOPK]
                pair_start = len(pairs)
                for concept_index, similarity_score, alias_text in ranked_candidates:
                    pairs.append((query_texts[batch_index], self._candidate_text_onto(field_ontology.concepts[concept_index])))
                slices.append((pair_start, len(pairs)))
                candidate_groups.append(ranked_candidates)
            logits = self._raw_logits(pairs) if pairs else numpy.array([], dtype=float)
            for annotation_value, (pair_start, pair_end), ranked_candidates in zip(batch, slices, candidate_groups):
                if pair_end <= pair_start:
                    results[annotation_value] = MapResult(field, annotation_value, False, 'bond_rejected', annotation_value, 'unknown', reason='no_candidate')
                    continue
                batch_logits = logits[pair_start:pair_end]
                order = numpy.argsort(-batch_logits)
                ranked = []
                for rank_index in order[:5]:
                    ranked_candidate = ranked_candidates[int(rank_index)]
                    concept_index = ranked_candidate[0]
                    cosine_score = ranked_candidate[1]
                    alias = ranked_candidate[2]
                    ontology_concept = field_ontology.concepts[concept_index]
                    candidate_probability = self._sigmoid(batch_logits[int(rank_index)])
                    lexical_similarity = max([lexical_score(annotation_value, ontology_concept.label)] + [lexical_score(annotation_value, reference_synonym.text) for reference_synonym in ontology_concept.synonyms[:50]])
                    ranked.append({'code': ontology_concept.code, 'label': ontology_concept.label, 'cosine': float(cosine_score), 'bond_prob': float(candidate_probability), 'lexical': float(lexical_similarity), 'definition': ontology_concept.definition[:600], 'matched_alias': alias})
                top = ranked[0]
                ontology_concept = field_ontology.concept(top['code'])
                best_probability = top['bond_prob']
                runner_up_probability = ranked[1]['bond_prob'] if len(ranked) > 1 else 0.0
                margin = best_probability - runner_up_probability
                cosine_score = top['cosine']
                lexical_similarity = top['lexical']
                match_decision = self._accept(field, best_probability, margin, cosine_score, lexical_similarity)
                accepted_match = match_decision[0]
                reason = match_decision[1]
                preserve = False
                if qualifier_conflict(annotation_value, ontology_concept.label):
                    accepted_match = False
                    reason = 'qualifier_conflict'
                elif _field_added_specificity(field, annotation_value, ontology_concept.label):
                    accepted_match = False
                    reason = 'added_specificity_guard'
                    ranked = [candidate_record for candidate_record in ranked if not _field_added_specificity(field, annotation_value, candidate_record['label'])]
                elif _generic_candidate(annotation_value, ontology_concept.label):
                    accepted_match = False
                    reason = 'generic_root_guard'
                elif granularity_loss_risk(annotation_value, ontology_concept.label):
                    if _safe_broader_code_only(field, annotation_value, ontology_concept.label, best_probability, cosine_score, lexical_similarity):
                        accepted_match = True
                        reason = 'broader_code_preserve_text'
                        preserve = True
                    else:
                        accepted_match = False
                        reason = 'granularity_needs_adjudication'
                if accepted_match:
                    results[annotation_value] = MapResult(field, annotation_value, True, 'bond_broader_code_preserve_text' if preserve else 'bond_normalization', ontology_concept.label, ontology_concept.code, cosine_score, best_probability, margin, lexical_similarity, '', preserve_original=preserve)
                else:
                    results[annotation_value] = MapResult(field, annotation_value, False, 'bond_rejected', ontology_concept.label, ontology_concept.code, cosine_score, best_probability, margin, lexical_similarity, reason)
                    useful = [candidate_record for candidate_record in ranked if not _generic_candidate(annotation_value, candidate_record['label']) and (not qualifier_conflict(annotation_value, candidate_record['label'])) and (not _field_added_specificity(field, annotation_value, candidate_record['label']))]
                    if useful and (best_probability >= 0.94 or cosine_score >= 0.68 or lexical_similarity >= 0.72):
                        self.gray_candidates[field, norm_space(annotation_value)] = useful[:5]

    #release matching models
    def unload_models(self):
        self.embedder = None
        self.reranker = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
BOND_QUERY_BATCH = int(os.environ.get('METAPPUCCINO_BOND_QUERY_BATCH', '192'))
BOND_EMBED_BATCH = int(os.environ.get('METAPPUCCINO_BOND_EMBED_BATCH', '1024'))
BOND_RERANK_BATCH = int(os.environ.get('METAPPUCCINO_BOND_RERANK_BATCH', '256'))

#split outside nested expressions
def _split_top_level_semicolons(input_value):
    cleaned_text = html.unescape(norm_space(input_value))
    if not cleaned_text:
        return []
    annotation_parts = []
    component_characters = []
    depths = [0, 0, 0]
    quote = None
    escaped = False
    for character in cleaned_text:
        if escaped:
            component_characters.append(character)
            escaped = False
            continue
        if character == '\\':
            component_characters.append(character)
            escaped = True
            continue
        if quote:
            component_characters.append(character)
            if character == quote:
                quote = None
            continue
        if character in {'"', "'"}:
            quote = character
            component_characters.append(character)
            continue
        if character == '(':
            depths[0] += 1
        elif character == ')':
            depths[0] = max(0, depths[0] - 1)
        elif character == '[':
            depths[1] += 1
        elif character == ']':
            depths[1] = max(0, depths[1] - 1)
        elif character == '{':
            depths[2] += 1
        elif character == '}':
            depths[2] = max(0, depths[2] - 1)
        elif character == ';' and sum(depths) == 0:
            annotation_part = ''.join(component_characters).strip()
            if annotation_part:
                annotation_parts.append(annotation_part)
            component_characters = []
            continue
        component_characters.append(character)
    annotation_part = ''.join(component_characters).strip()
    if annotation_part:
        annotation_parts.append(annotation_part)
    return annotation_parts

#split field into components
def _split_field_components(field, input_value, whole_matcher=None):
    cleaned_text = norm_space(input_value)
    if not cleaned_text:
        return []
    if whole_matcher is not None and whole_matcher(cleaned_text):
        return [cleaned_text]
    if field == 'cell_line':
        return split_semicolon(cleaned_text) or [cleaned_text]
    return _split_top_level_semicolons(cleaned_text) or [cleaned_text]

#split ontology codes
def _code_components(input_value: str) -> List[str]:
    return [norm_space(component) for component in _split_top_level_semicolons(input_value)] if norm_space(input_value) else []
_HEALTHY_CANONICAL_RE = re.compile('^(?:apparently\\s+)?(?:healthy|normal|unaffected|disease[- ]?free|non[- ]?diseased|not\\s+diseased|no\\s+(?:known\\s+)?disease|without\\s+disease)(?:\\s+(?:control|sample|tissue|donor|individual|subject|person|volunteer|group))?s?$', re.I)

#detect explicit healthy status
def explicit_healthy(input_value: str) -> bool:
    return bool(_HEALTHY_CANONICAL_RE.fullmatch(norm_text(input_value)))
MIN_RAW_SRA_RUN_COVERAGE = 0.9
RUN_BOND = True
RUN_BOND_AUTOMATIC_NONEXACT = False
RESUME_VERIFIED_LOCAL = True
SOURCE_FINGERPRINTS = {}
CONTEXTS_PER_VALUE = 3
RAW_CONTEXT_FIELDS = ('sample_title', 'sample_description', 'sample_name', 'source_name', 'tissue_lib', 'tissue_type', 'host_phenotype', 'host_body_site', 'sampling_site', 'sample_metadata_ncbi', 'description', 'cell_line', 'cell_type', 'library_name', 'library_construction_protocol', 'treatment', 'disease', 'sex', 'age', 'organism', 'library_selection', 'library_strategy')
RAW_SAMPLE_BLOOD = re.compile('(?i)\\b(?:peripheral\\s+blood|whole\\s+blood|cord\\s+blood|blood\\s+(?:sample|specimen)|pbmc|pbmcs)\\b')
RAW_SAMPLE_MARROW = re.compile('(?i)\\b(?:bone\\s+marrow|marrow\\s+(?:sample|aspirate))\\b')
RAW_SAMPLE_METASTASIS = re.compile('(?i)\\b(?:metastatic|metastases|metastasis|secondary\\s+(?:tumou?r|lesion))\\b')
RAW_NEGATED_METASTASIS = re.compile('(?i)\\b(?:non[- ]metastatic|no\\s+metastasis|without\\s+metastasis)\\b')
RAW_SAMPLE_ADJACENT = re.compile('(?i)\\b(?:adjacent\\s+(?:normal|healthy|non[- ]?tumou?r)|normal\\s+adjacent|tumou?r[- ]adjacent\\s+normal)\\b')
RAW_SAMPLE_MALIGNANT = re.compile('(?i)\\b(?:malignant\\s+(?:cells?|tissue)|tumou?r\\s+(?:cells?|tissue|sample|biopsy)|cancer\\s+(?:cells?|tissue|sample))\\b')
RAW_SAMPLE_SINGLECELL = re.compile('(?i)\\b(?:10x\\s*genomics|chromium|drop[- ]seq|single[- ]cell|sc[- ]rna[- ]seq|smart[- ]seq)\\b')

#attach raw sample context
def attach_raw_sra_context(metadata, output_dir):
    paths = RAW_FILES
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError('Missing mandatory RAW SRA file (' + label + '): ' + str(path))
    field_limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(field_limit)
            break
        except OverflowError:
            field_limit //= 10
    run_count = len(metadata)
    positions = {str(annotation_value): row_index for row_index, annotation_value in enumerate(metadata.run_accession.astype(str).tolist())}
    snippets = [''] * run_count
    provenance = [''] * run_count
    matched = numpy.zeros(run_count, dtype=numpy.uint8)
    duplicate_examples = []
    per_file = {}
    for label, path in paths.items():
        scanned = 0
        hit = 0
        conflicts = 0
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf-8', errors='replace', newline='') as stream:
            reader = csv.reader(stream, delimiter='\t')
            header = next(reader)
            columns = {name.strip().lower(): row_index for row_index, name in enumerate(header)}
            run_index = columns.get('run_accession')
            if run_index is None:
                raise ValueError(str(path) + ' has no run_accession column')
            chosen = [(name, columns[name]) for name in RAW_CONTEXT_FIELDS if name in columns]
            if not chosen:
                raise ValueError(str(path) + ' contains no recognizable sample evidence columns')
            for values in reader:
                scanned += 1
                if run_index >= len(values):
                    continue
                record_identifier = values[run_index].strip()
                row_indices = positions.get(record_identifier)
                if row_indices is None:
                    continue
                hit += 1
                data = []
                for name, column_name in chosen:
                    if column_name < len(values):
                        item = norm_space(values[column_name])
                        if item and item.casefold() not in UNKNOWN_TOKENS:
                            data.append(name + '=' + item[:480])
                sample_context = ' | '.join(data)[:2400]
                if matched[row_indices]:
                    if sample_context and sample_context != snippets[row_indices]:
                        conflicts += 1
                        if len(duplicate_examples) < 5000:
                            duplicate_examples.append({'run_accession': record_identifier, 'raw_file': label, 'previous_context': snippets[row_indices][:600], 'other_context': sample_context[:600]})
                        if len(sample_context) > len(snippets[row_indices]):
                            snippets[row_indices] = sample_context
                            provenance[row_indices] = label
                    continue
                matched[row_indices] = 1
                provenance[row_indices] = label
                snippets[row_indices] = sample_context
        per_file[label] = {'rows_scanned': scanned, 'rows_matching_completed': hit, 'conflicting_duplicate_rows': conflicts, 'path': str(path), 'sha256': sha256_file(path)}
        print(f'[RAW SRA] {label} scanned={scanned:,} matched={hit:,} conflicting_duplicates={conflicts:,}', flush=True)
    coverage = float(matched.sum()) / max(run_count, 1)
    summary = {'matched_runs': int(matched.sum()), 'completed_runs': run_count, 'coverage': coverage, 'sources': per_file}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'raw_sra_evidence_coverage.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    pandas.DataFrame(duplicate_examples, columns=['run_accession', 'raw_file', 'previous_context', 'other_context']).to_csv(output_dir / 'raw_sra_conflicting_duplicate_records.csv.gz', index=False, compression='gzip')
    if coverage < MIN_RAW_SRA_RUN_COVERAGE:
        raise RuntimeError(f'RAW SRA matching too low: {coverage:.2%}. Review TSV format, file identity, and run_accession.')
    metadata['__raw_sra_context'] = snippets
    metadata['__raw_sra_source'] = provenance
    metadata['__raw_sra_match'] = matched.astype(bool)
    metadata['__summary'] = snippets
    evidence_frame = pandas.DataFrame({'run_accession': metadata.run_accession.astype(str).to_numpy(), 'raw_sra_file': provenance, 'raw_sra_match': matched, 'raw_sra_sample_context': snippets})
    evidence_frame.to_csv(output_dir / 'raw_sra_sample_evidence_by_run.csv.gz', index=False, compression='gzip')
    metadata.loc[~metadata['__raw_sra_match'], ['run_accession', '__branch']].to_csv(output_dir / 'missing_raw_sra_evidence_runs.csv.gz', index=False, compression='gzip')
    return (metadata, summary)

#identify raw biological evidence
def raw_sample_flags(text):
    if not text:
        return set()
    flags = set()
    if RAW_SAMPLE_BLOOD.search(text):
        flags.add('blood_or_pbmc_mentioned')
    if RAW_SAMPLE_MARROW.search(text):
        flags.add('bone_marrow_mentioned')
    if RAW_SAMPLE_METASTASIS.search(text) and (not RAW_NEGATED_METASTASIS.search(text)):
        flags.add('metastasis_mentioned')
    if RAW_SAMPLE_ADJACENT.search(text):
        flags.add('adjacent_normal_mentioned')
    if RAW_SAMPLE_MALIGNANT.search(text):
        flags.add('tumor_material_mentioned')
    if RAW_SAMPLE_SINGLECELL.search(text):
        flags.add('single_cell_protocol_mentioned')
    return flags
BIO = ('cell_type', 'organ', 'biopsy_site', 'disease', 'cell_line')
CODE_FOR = {'cell_type': 'cl_code', 'organ': 'organ_uberon_code', 'biopsy_site': 'bs_uberon_code', 'disease': 'do_code', 'cell_line': 'cellosaurus_code'}
METADATA_FIELDS = tuple((input_value for input_value in CORE_FIELDS if input_value not in set(CODE_FOR.values())))
TEXT_FIELDS = tuple((input_value for input_value in METADATA_FIELDS if input_value != 'run_accession'))
REVIEW_COLS = ['review_id', 'review_kind', 'context_signature', 'source_evidence_field', 'source_evidence_value', 'source_column', 'original_value', 'occurrences', 'distinct_runs', 'status', 'reason', 'mapping_method', 'result_value', 'result_code', 'candidate_1_field', 'candidate_1_value', 'candidate_1_code', 'candidate_1_bond_prob', 'candidate_1_cosine', 'candidate_1_lexical', 'suggested_target_columns', 'possible_other_fields', 'context_variation', 'original_code_examples', 'example_run_accessions', 'example_study_accessions', 'example_contexts_json', 'decision', 'decision_target_column', 'decision_value', 'decision_code', 'decision_scope', 'decision_evidence', 'raw_sra_sample_example_1', 'raw_sra_sample_example_2', 'raw_sra_sample_example_3', 'raw_sra_found', 'raw_sra_flag_examples', 'review_priority', 'candidate_2_field', 'candidate_2_value', 'candidate_2_code', 'candidate_3_field', 'candidate_3_value', 'candidate_3_code']
PENDING_STATUSES = {'REVIEW_UNMAPPED', 'REVIEW_OPEN_VOCABULARY', 'REVIEW_POTENTIAL_WRONG_COLUMN', 'REVIEW_GRANULARITY', 'REVIEW_BOND_CANDIDATE', 'REVIEW_AMBIGUOUS_ALIAS', 'REVIEW_NONCANONICAL', 'REVIEW_CONFLICT'}
TECH_CANON = {'library_selection': {'poly a': 'polyA', 'poly(a)': 'polyA', 'polya': 'polyA', 'inverse rrna': 'inverse rRNA', 'inverse ribosomal rna': 'inverse rRNA', 'hybrid selection': 'hybrid selection', 'small rna': 'small RNA', 'total rna': 'total RNA', 'other': 'other'}, 'sequencing_source': {'bulk': 'bulk', 'bulk rna seq': 'bulk', 'single cell': 'single_cell_unknown', 'single-cell': 'single_cell_unknown', 'single cell unknown': 'single_cell_unknown', 'single_cell': 'single_cell_unknown', 'single_cell_unknown': 'single_cell_unknown', 'single cell droplet': 'single_cell_droplet_like', 'single_cell_droplet': 'single_cell_droplet_like', 'single cell droplet like': 'single_cell_droplet_like', 'single_cell_droplet_like': 'single_cell_droplet_like', 'single cell plate': 'single_cell_plate_like', 'single_cell_plate': 'single_cell_plate_like', 'single cell plate like': 'single_cell_plate_like', 'single_cell_plate_like': 'single_cell_plate_like', 'spatial': 'spatial'}, 'biopsy_type': {'primary': 'primary', 'metastasis': 'metastasis', 'metastatic': 'metastasis', 'blood': 'blood', 'unknown': 'unknown'}, 'sex': {'male': 'male', 'female': 'female', 'm': 'male', 'f': 'female', 'unknown': 'unknown'}, 'is_cancer': {'true': 'true', 'false': 'false', 'yes': 'true', 'no': 'false', '1': 'true', '0': 'false', 'unknown': 'unknown'}, 'library_strategy': {'rna seq': 'RNA-Seq', 'rna-seq': 'RNA-Seq', 'rna seq (transcriptomic)': 'RNA-Seq'}}
SUPPORTED_CANON_VALUES = {'library_selection': set(TECH_CANON['library_selection'].values()) | {'unknown'}, 'sequencing_source': set(TECH_CANON['sequencing_source'].values()) | {'unknown'}, 'biopsy_type': set(TECH_CANON['biopsy_type'].values()), 'sex': {'male', 'female', 'unknown'}, 'is_cancer': {'true', 'false', 'unknown'}}
FIELD_HINTS = {'treatment': ['\\b(?:treated with|treatment with|chemotherap\\w*|radiotherap\\w*|drug[- ]treated|administered|inhibitor treatment|exposed to|exposure to)\\b', '\\b\\d+(?:\\.\\d+)?\\s*(?:mg|ug|µg|ng|nm|mm|µm|um)\\s*(?:/\\s*kg|/\\s*ml)?\\b'], 'treatment_time': ['\\b(?:post[- ]?treatment|after (?:drug|therapy|exposure)|following treatment)\\b', '^\\s*\\d+(?:\\.\\d+)?\\s*(?:hours?|hrs?|days?|weeks?|months?|minutes?|mins?)\\s*$'], 'response': ['\\b(?:responder|non[- ]?responder|complete response|partial response|stable disease|progressive disease|sensitive to|resistant to)\\b'], 'age': ['^\\s*\\d+(?:\\.\\d+)?\\s*(?:years?|yrs?|months?|days?)\\s*(?:old)?\\s*$'], 'sex': ['^\\s*(?:male|female|m|f)\\s*$'], 'sequencing_source': ['\\b(?:10x genomics|chromium|drop[- ]seq|smart[- ]seq|sc[- ]rna[- ]seq|single[- ]cell|spatial transcriptom)\\b'], 'library_selection': ['\\b(?:poly[- ]?a|oligo[- ]?dt|ribo[- ]?zero|rrna depletion|total rna|small rna|hybrid capture)\\b'], 'library_strategy': ['\\b(?:rna[- ]seq|mirna[- ]seq|chip[- ]seq|atac[- ]seq|wgs|wxs)\\b'], 'instrument_platform': ['\\b(?:illumina|novaseq|hiseq|nextseq|miseq|ion torrent|pacbio|nanopore|bgiseq|dnbseq)\\b'], 'base_count': ['^\\s*[0-9][0-9, ]*\\s*$'], 'is_cancer': ['^\\s*(?:true|false|yes|no|0|1)\\s*$'], 'biopsy_type': ['^\\s*(?:metastatic|metastasis|primary|blood)\\s*$'], 'ethnicity': ['\\b(?:european|african|asian|hispanic|latino|ancestry|ethnic)\\b']}
COMPILED_HINTS = {lookup_key: [re.compile(release_file, re.I) for release_file in patterns] for lookup_key, patterns in FIELD_HINTS.items()}

#identify normalization decision
def item_id(field: str, value: str) -> str:
    return hashlib.sha256((field + '\x00' + norm_space(value)).encode('utf-8')).hexdigest()[:24]

#detect suspicious annotation labels
def suspicious_label_matches(value: str, field: str) -> List[str]:
    if is_missing_for_fill(value):
        return []
    cleaned_text = norm_space(value)
    matches = []
    for target, patterns in COMPILED_HINTS.items():
        if target != field and (not (field == 'age' and target == 'treatment_time')) and any((label_pattern.search(cleaned_text) for label_pattern in patterns)):
            matches.append(target)
    if field != 'base_count' and field != 'age' and re.fullmatch('[\\d, ]{4,}', cleaned_text):
        matches.append('base_count')
    return sorted(set(matches))

#find exact biological matches
def _map_exact_only(field, value, ontologies, cello):
    if field == 'cell_line':
        if norm_cell_line(value) in getattr(cello, 'nonhuman_only_aliases', set()):
            return None
        ids = cello_candidate_indices(cello, value)
        if len(ids) != 1:
            return None
        record_position = ids[0]
        source_record = cello.records[record_position]
        if not cello_identity_is_globally_safe(cello, value, record_position):
            return None
        names = set(cello.name_index.get(norm_cell_line(value), []))
        if record_position in names or safe_exact_synonym(field, value, source_record.name):
            return (source_record.code, source_record.name, 'exact_name' if record_position in names else 'exact_synonym')
        return None
    hit = safe_ontology_exact(ontologies[field], field, value)
    if hit is None:
        return None
    return (hit[1].code, hit[1].label, hit[2])

#search related ontology fields
def other_ontology_matches(field: str, annotation_value: str, ontologies, cello):
    matches = {}
    for target in BIO:
        if target == field:
            continue
        try:
            exact = _map_exact_only(target, annotation_value, ontologies, cello)
        except Exception:
            exact = None
        if exact:
            matches[target] = exact
    return matches

#validate proposed biological mapping
def safe_stage1_mapping(field: str, raw: str, result: MapResult, cross: dict, allow_bond_auto: bool):
    if not result or not result.accepted or (not result.code) or is_unknown(result.code):
        return (False, 'no_safe_ontology_code')
    value = strip_cello_mark(raw)
    label = strip_cello_mark(result.name)
    if cross and field not in {'organ', 'biopsy_site'}:
        return (False, 'other_exact_ontology_type_exists')
    if qualifier_conflict(value, label):
        return (False, 'conflicting_qualifiers')
    if (granularity_loss_risk(value, label) or _field_added_specificity(field, value, label)) and (not (result.method == 'exact_synonym_official' and result.preserve_original)):
        return (False, 'granularity_or_added_specificity')
    if field == 'cell_line' and (is_short_or_acronym(value) and norm_cell_line(value) != norm_cell_line(label)):
        return (False, 'short_cellosaurus_alias')
    if re.search('(?:\\+|\\bCD\\d+\\s*[-+])', value, re.I) and (not re.search('(?:\\+|\\bCD\\d+\\s*[-+])', label, re.I)):
        return (False, 'cell_surface_marker_granularity')
    if result.method in ('exact_name', 'exact_synonym_safe', 'exact_synonym', 'exact_synonym_official'):
        if result.method == 'exact_synonym' and is_short_or_acronym(value):
            return (False, 'short_ambiguous_synonym')
        return (True, 'exact_mapping')
    if not allow_bond_auto:
        return (False, 'bond_candidate_requires_review')
    numeric = (result.bond_prob, result.cosine, result.lexical, result.margin)
    if not all((numpy.isfinite(component_text) for component_text in numeric)):
        return (False, 'uncalibrated_bond_scores')
    if result.bond_prob >= 0.997 and result.cosine >= 0.8 and (result.lexical >= 0.93) and (result.margin >= 0.025) and (not result.preserve_original):
        return (True, 'strict_bond_mapping')
    return (False, 'insufficient_bond_concordance')

#read preliminary annotations
def read_preliminary_input(normalization_options):
    metadata_tables = []
    for label, path in COMPLETED_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing completed {label}: {path}')
        print(f'[COMPLETED] {label}: {path}', flush=True)
        table = pandas.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
        table.columns = [column_label.strip() for column_label in table.columns]
        if 'run_accession' not in table:
            raise ValueError(f'{path}: missing run_accession')
        if list(table.columns) != INPUT_COLUMNS:
            raise RuntimeError(f'Unexpected 23-column input schema in {path}: {list(table.columns)}')
        for column_name in ('cellosaurus_code', 'cl_code'):
            table[column_name] = 'unknown'
        table['__branch'] = label
        table['__summary'] = ''
        metadata_tables.append(table)
    metadata = pandas.concat(metadata_tables, ignore_index=True)
    metadata['run_accession'] = metadata['run_accession'].astype(str).str.strip()
    good = metadata['run_accession'].str.fullmatch('(?:SRR|ERR|DRR)\\d+', case=False)
    metadata.loc[~good, ['run_accession', '__branch']].to_csv(Path(normalization_options.output_dir) / 'dropped_invalid_accessions.csv.gz', index=False, compression='gzip')
    metadata = metadata.loc[good].copy()
    if metadata['run_accession'].duplicated().any():
        bad = metadata.loc[metadata['run_accession'].duplicated(keep=False), ['run_accession', '__branch']]
        bad.to_csv(Path(normalization_options.output_dir) / 'duplicate_accessions.csv.gz', index=False, compression='gzip')
        raise RuntimeError('Duplicate valid run IDs: manual review required; refusing silent deduplication')
    metadata = metadata.reset_index(drop=True)
    if metadata['run_accession'].duplicated().any():
        raise AssertionError('Duplicate run_accession')
    print(f'[COMPLETED] valid distinct runs={len(metadata):,}', flush=True)
    return metadata

#download missing ontology files
def download_references(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, url in REFERENCE_URLS.items():
        path = directory / name
        if path.is_file() and path.stat().st_size:
            continue
        print(f'[DOWNLOAD] {url} -> {path}', flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            pending = Path(temporary) / name
            try:
                with urlopen(url, timeout=180) as response, pending.open('wb') as stream:
                    shutil.copyfileobj(response, stream)
                    size = response.headers.get('Content-Length')
                with pending.open('rb') as stream:
                    header = stream.read(4096).lower()
                if not header or b'<html' in header or (size and pending.stat().st_size != int(size)):
                    raise ValueError('incomplete reference or unexpected content')
                os.replace(pending, path)
            except Exception as error:
                raise RuntimeError(f'Could not download {url} to {path}: {error}') from error

#prepare ontology references
def setup_references(normalization_options):
    global RESOURCE_PATHS, DATA_DIR, CACHE_DIR, ENABLE_BOND
    DATA_DIR = REFERENCE_DIRECTORY
    CACHE_DIR = OUTPUT_DIRECTORY / 'cache' / 'local_stage1_only'
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ENABLE_BOND = RUN_BOND
    RESOURCE_PATHS = {lookup_key: DATA_DIR / name for lookup_key, name in {'cl_obo': 'cl.obo', 'uberon_obo': 'uberon-basic.obo', 'uberon_owl': 'uberon.owl', 'doid_obo': 'doid.obo', 'doid_owl': 'doid.owl', 'ncbitaxon_obo': 'ncbitaxon.obo', 'cellosaurus_txt': 'cellosaurus.txt'}.items()}
    expected = None
    if REFERENCE_MANIFEST is not None:
        expected = json.loads(REFERENCE_MANIFEST.read_text(encoding='utf-8'))
    download_references(DATA_DIR)
    manifest = {}
    #check references before matching
    for name, path in RESOURCE_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError('Missing mandatory ontology reference: ' + str(path))
        actual = {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)}
        if expected is not None:
            old = expected.get(name)
            if not isinstance(old, dict) or not old.get('sha256'):
                raise ValueError(f'No verified SHA256 for {name} in {REFERENCE_MANIFEST}')
            if actual['sha256'] != old['sha256'] or actual['bytes'] != old.get('bytes'):
                raise RuntimeError(f'Reference {name} changed since the reference manifest: {path}. Refusing to reuse.')
        manifest[name] = actual
    reference_hash = hashlib.sha256(json.dumps({lookup_key: annotation_value['sha256'] for lookup_key, annotation_value in sorted(manifest.items())}, sort_keys=True).encode()).hexdigest()
    manifest_out = OUTPUT_DIRECTORY / 'resource_manifest.json'
    if manifest_out.exists():
        previous = json.loads(manifest_out.read_text(encoding='utf-8'))
        if previous != manifest:
            raise RuntimeError('BondOntology reference changed within the same output directory')
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print('[ONTOLOGY] Reference fingerprints recorded', flush=True)
    taxa = human_taxon_ancestors(RESOURCE_PATHS['ncbitaxon_obo'])
    cell_ontology = parse_bond_obo(RESOURCE_PATHS['cl_obo'], 'CL:', taxa)
    uberon = parse_bond_obo(RESOURCE_PATHS['uberon_obo'], 'UBERON:', taxa)
    uberon = apply_uberon_owl_taxon_filter(uberon, RESOURCE_PATHS['uberon_owl'], taxa)
    doid = parse_bond_obo(RESOURCE_PATHS['doid_obo'], 'DOID:', taxa)
    doid = enrich_doid_locations_from_owl(doid, RESOURCE_PATHS['doid_owl'])
    cello = parse_cellosaurus_human(RESOURCE_PATHS['cellosaurus_txt'])
    cello = attach_nonhuman_cellosaurus_aliases(cello, RESOURCE_PATHS['cellosaurus_txt'])
    return (({'cell_type': cell_ontology, 'organ': uberon, 'biopsy_site': uberon, 'disease': doid}, cello), manifest, reference_hash)

#count distinct annotation components
def component_counter(metadata, field, cello=None):
    counts = Counter()
    whole_matcher = (lambda input_value: cello.exact_match(input_value) is not None) if field == 'cell_line' and cello is not None else None
    for input_value, occurrence_count in metadata[field].astype(str).value_counts(dropna=False).items():
        for part in _split_field_components(field, input_value, whole_matcher):
            if norm_space(part):
                counts[norm_space(part)] += int(occurrence_count)
    return counts

#build biological mappings
def build_bio_mappings(metadata, ontologies, cello, normalization_options, fingerprint):
    global BOND_MODEL_REVISIONS
    results = {}
    bond_normalizer = SpecificityAwareBondNormalizer(ontologies, cello)
    code_hash = sha256_file(Path(__file__))
    source_hash = SOURCE_FINGERPRINTS
    model_commits = {}
    if RUN_BOND:
        bond_normalizer._load_models()
        embed_config = bond_normalizer.embedder._first_module().auto_model.config
        rerank_config = bond_normalizer.reranker.model.config
        model_commits = {BOND_EMBED_MODEL: getattr(embed_config, '_commit_hash', '') or '', BOND_RERANK_MODEL: getattr(rerank_config, '_commit_hash', '') or ''}
        BOND_MODEL_REVISIONS = dict(model_commits)
        if not all((len(annotation_value) >= 32 for annotation_value in model_commits.values())):
            print('[CACHE] No model commit verified on loaded BOND models: no cache resume.', flush=True)
    for field in BIO:
        match_count = component_counter(metadata, field, cello)
        input_hash = hashlib.sha256(json.dumps(sorted(match_count.items()), ensure_ascii=False).encode('utf-8')).hexdigest()
        signature = hashlib.sha256(json.dumps({'field': field, 'input': input_hash, 'source': source_hash, 'ontology': fingerprint, 'code': code_hash, 'models': model_commits, 'auto': RUN_BOND_AUTOMATIC_NONEXACT}, sort_keys=True).encode()).hexdigest()
        cache_file = CACHE_DIR / f'bond_mapping_{field}_{signature}.pkl'
        meta_file = Path(str(cache_file) + '.sha256')
        reusable = not NO_BOND_CACHE and RESUME_VERIFIED_LOCAL and (not RUN_BOND or all((len(annotation_value) >= 32 for annotation_value in model_commits.values())))
        if reusable and cache_file.exists() and meta_file.exists() and (sha256_file(cache_file) == meta_file.read_text().strip()):
            try:
                with cache_file.open('rb') as cache_stream:
                    payload = pickle.load(cache_stream)
                if isinstance(payload, dict) and set(payload) == set(match_count):
                    results[field] = payload
                    print('[CACHE VERIFIED] BOND field ' + field, flush=True)
                    continue
            except (OSError, EOFError, pickle.UnpicklingError, ValueError):
                pass
        print(f'[BOND] {field}: unique components={len(match_count):,}, occurrences={sum(match_count.values()):,}', flush=True)
        lookup_terms = {value: strip_cello_mark(value) or 'unknown' if field in MARKED_FIELDS else value for value in match_count}
        field_mappings = bond_normalizer.normalize_values(field, list(dict.fromkeys(lookup_terms.values())))
        if field != 'cell_line':
            for value, mapping_result in field_mappings.items():
                if mapping_result.accepted or is_missing_for_fill(value):
                    continue
                exact_match_result = ontologies[field].exact_match(value)
                if exact_match_result and exact_match_result[2] == 'exact_synonym' and (not is_short_or_acronym(value)) and (not qualifier_conflict(value, exact_match_result[1].label)):
                    mapping_result.accepted = True
                    mapping_result.method = 'exact_synonym_official'
                    mapping_result.name = exact_match_result[1].label
                    mapping_result.code = exact_match_result[1].code
                    mapping_result.preserve_original = granularity_loss_risk(value, exact_match_result[1].label) or _field_added_specificity(field, value, exact_match_result[1].label)
        records = {}
        for original_value, value in lookup_terms.items():
            result = field_mappings[value]
            cross = other_ontology_matches(field, value, ontologies, cello)
            mapping_decision = safe_stage1_mapping(field, value, result, cross, RUN_BOND_AUTOMATIC_NONEXACT)
            accept = mapping_decision[0]
            why = mapping_decision[1]
            if accept and field == 'organ' and re.search('(?i)\\b(?:tissue sample|blood sample|tumou?r tissue|cell suspension|primary sample|adjacent normal)\\b', value):
                accept = False
                why = 'sample_material_in_organ'
            records[original_value] = {'result': result, 'accepted': accept, 'why': why, 'cross': cross, 'occurrences': match_count[original_value], 'alternatives': bond_normalizer.gray_candidates.get((field, norm_space(value)), []) if field != 'cell_line' else []}
        results[field] = records
        if reusable:
            partial_cache_file = Path(str(cache_file) + '.partial')
            with partial_cache_file.open('wb') as cache_stream:
                pickle.dump(records, cache_stream, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(partial_cache_file, cache_file)
            meta_file.write_text(sha256_file(cache_file), encoding='utf-8')
        print(f"[BOND] {field}: accepted={sum((input_value['accepted'] for input_value in records.values())):,}", flush=True)
    bond_normalizer.unload_models()
    mapping_rows = []
    for field, values in results.items():
        for raw, entry in values.items():
            mapping_result = entry['result']
            mapping_rows.append({'source_column': field, 'original_value': raw, 'occurrences': entry['occurrences'], 'applied': bool(entry['accepted']), 'reason': entry['why'], 'mapping_method': mapping_result.method, 'suggested_value': mapping_result.name, 'suggested_code': mapping_result.code, 'text_preserved': bool(mapping_result.preserve_original), 'bond_probability': mapping_result.bond_prob, 'bond_cosine': mapping_result.cosine, 'bond_lexical': mapping_result.lexical, 'bond_margin': mapping_result.margin, 'other_possible_fields': '; '.join(sorted(entry['cross']))})
    pandas.DataFrame(mapping_rows).to_csv(OUTPUT_DIRECTORY / 'all_ontology_mapping_decisions.csv.gz', index=False, compression='gzip')
    return results

#apply accepted biological mappings
def normalize_output(metadata, mappings, normalization_options):
    changes = []
    field = 'library_strategy'
    cache = {}
    for original_value in metadata[field].astype(str).unique():
        cache[str(original_value)] = normalize_library_strategy_value(str(original_value))
    new = metadata[field].astype(str).map(cache)
    changed = new != metadata[field].astype(str)
    for value, count in metadata.loc[changed, field].value_counts().items():
        changes.append((field, value, cache[value], 'canonical_RNA-Seq_spelling', int(count)))
    metadata[field] = new
    #normalize each biological field separately
    for field in BIO:
        code_column = CODE_FOR[field]
        updated_mapping = {}
        for full in metadata[field].astype(str).unique():
            pieces = [full] if field == 'cell_line' and full in mappings[field] else _split_field_components(field, full)
            if not pieces:
                pieces = ['unknown']
            normalized = []
            codes = []
            #match each component independently
            for component in pieces:
                component = norm_space(component)
                if is_missing_for_fill(component):
                    normalized.append('unknown')
                    codes.append('unknown')
                    continue
                entry = mappings[field].get(component)
                if entry and entry['accepted']:
                    mapping_result = entry['result']
                    label = component if mapping_result.preserve_original else mapping_result.name
                    if field in MARKED_FIELDS and component.endswith('*'):
                        label = label.rstrip('*').rstrip() + '*'
                    normalized.append(label)
                    codes.append(mapping_result.code)
                else:
                    normalized.append(component)
                    codes.append('unknown')
            updated_mapping[full] = ('; '.join(normalized), '; '.join(codes))
        old = metadata[field].astype(str)
        final = old.map(lambda input_value: updated_mapping[input_value][0])
        matched_code = old.map(lambda input_value: updated_mapping[input_value][1])
        changed = old != final
        for field_value, occurrence_count in old[changed].value_counts().items():
            changes.append((field, field_value, updated_mapping[field_value][0], 'ontology_safe', int(occurrence_count)))
        metadata[field] = final
        metadata[code_column] = matched_code
    annotation_changes = pandas.DataFrame(changes, columns=['column', 'old_value', 'new_value', 'reason', 'occurrences'])
    annotation_changes.to_csv(Path(normalization_options.output_dir) / 'automatic_changes_by_unique_value.csv.gz', index=False, compression='gzip')
    return metadata

#collect counts and examples
def annotated_counts_and_examples(metadata, original, field, componentized, limit=3, whole_matcher=None):
    counts = Counter()
    example = defaultdict(list)
    contexts_seen = defaultdict(set)
    fields_context = [context_field for context_field in ('study_accession', 'instrument_platform', 'library_selection', 'library_strategy', 'base_count', 'sequencing_source', 'biopsy_site', 'biopsy_type', 'cell_line', 'cell_type', 'organ', 'disease', 'is_cancer', 'treatment', 'treatment_time', 'response', 'age', 'sex', 'ethnicity') if context_field in original.columns]
    values = original[field].astype(str).tolist()
    run = original['run_accession'].astype(str).tolist()
    study = original['study_accession'].astype(str).tolist()
    for row_index, annotation_value in enumerate(values):
        pieces = _split_field_components(field, annotation_value, whole_matcher) or [annotation_value] if componentized else [annotation_value]
        unique_in_run = set()
        for piece in pieces:
            key = norm_space(piece)
            if key in unique_in_run:
                continue
            if not key:
                key = ''
            unique_in_run.add(key)
            counts[key] += 1
            if len(example[key]) >= limit:
                continue
            unique_sample_signature = (study[row_index], str(original.at[row_index, '__raw_sra_context'])[:420] if '__raw_sra_context' in original.columns else '')
            if unique_sample_signature in contexts_seen[key] and len(example[key]) >= 1:
                continue
            context = {column_name: str(original.at[row_index, column_name])[:350] for column_name in fields_context if column_name in original}
            if field in BIO and CODE_FOR[field] in original.columns:
                context['original_input_code'] = str(original.at[row_index, CODE_FOR[field]])[:350]
            if '__raw_sra_context' in original.columns:
                context['raw_sra_sample_fields'] = str(original.at[row_index, '__raw_sra_context'])[:1700]
                context['raw_sra_source_file'] = str(original.at[row_index, '__raw_sra_source'])
                context['raw_sra_evidence_flags'] = '; '.join(sorted(raw_sample_flags(str(original.at[row_index, '__raw_sra_context']))))
            example[key].append({'run_accession': run[row_index], 'study_accession': study[row_index], 'context': context})
            contexts_seen[key].add(unique_sample_signature)
    return (counts, example)

#describe an observed value
def _inventory_record(field, value, occurrences, examples, mappings, ontologies, cello, normalization_options):
    is_bio = field in BIO
    candidates = []
    possible_onto = {}
    hint = []
    reason = ''
    code = ''
    resultvalue = value
    method = 'unchanged'
    status = 'AUTO_UNCHANGED'
    for context_example in examples:
        study_accession = str(context_example['context'].get('study_accession', ''))
    if is_bio:
        healthy = field == 'disease' and explicit_healthy(value)
        if healthy:
            status = 'AUTO_CANONICAL'
            method = 'healthy_exact'
            resultvalue = 'healthy'
        mapping_details = mappings[field].get(value)
        if mapping_details:
            mapping_result = mapping_details['result']
            possible_onto = mapping_details['cross']
            method = mapping_result.method
            if mapping_details['accepted']:
                status = 'AUTO_MAPPED'
                code = mapping_result.code
                resultvalue = value if mapping_result.preserve_original else mapping_result.name
            elif not is_missing_for_fill(value) and (not healthy):
                status = 'REVIEW_BOND_CANDIDATE' if mapping_result.code and (not is_unknown(mapping_result.code)) else 'REVIEW_UNMAPPED'
                reason = mapping_details['why'] or mapping_result.reason or 'no secure mapping'
            if mapping_result.code and (not is_unknown(mapping_result.code)):
                candidates.append((field, mapping_result.name, mapping_result.code, mapping_result.bond_prob, mapping_result.cosine, mapping_result.lexical))
            for alternative in mapping_details.get('alternatives', []):
                if alternative.get('code') and all((candidate_record[2] != alternative['code'] for candidate_record in candidates)):
                    candidates.append((field, alternative.get('label', ''), alternative['code'], alternative.get('bond_prob', float('nan')), alternative.get('cosine', float('nan')), alternative.get('lexical', float('nan'))))
                if len(candidates) >= 3:
                    break
        elif not is_missing_for_fill(value) and (not (field == 'disease' and explicit_healthy(value))):
            status = 'REVIEW_UNMAPPED'
            reason = 'value has no mapping'
    else:
        if field in ('library_selection', 'sequencing_source', 'library_strategy'):
            resultvalue = value
            method = 'already_applied_technical_rule'
        else:
            resultvalue = value
            method = 'deferred_no_stage1_normalization'
        status = 'AUTO_UNCHANGED'
        if field in SUPPORTED_CANON_VALUES and resultvalue not in SUPPORTED_CANON_VALUES[field] and (not is_missing_for_fill(resultvalue)):
            status = 'REVIEW_NONCANONICAL'
            reason = 'noncanonical enumerated metadata'
        if field == 'base_count' and (not is_missing_for_fill(value)) and (not re.fullmatch('[0-9][0-9 ,]*', value)):
            status = 'REVIEW_NONCANONICAL'
            reason = 'non-integer base_count'
        if field == 'age' and (not is_missing_for_fill(value)) and (not re.fullmatch('(?i)\\s*(?:\\d{1,3}(?:\\.\\d+)?|\\d{1,3}(?:\\.\\d+)?\\s*(?:years?|yrs?|y)\\s*(?:old)?)\\s*', value)):
            status = 'REVIEW_NONCANONICAL'
            reason = 'nontrivial age expression or range'
        if field in ('treatment', 'treatment_time', 'response', 'ethnicity', 'instrument_platform', 'library_strategy') and (not is_missing_for_fill(value)) and (status == 'AUTO_UNCHANGED'):
            status = 'REVIEW_OPEN_VOCABULARY'
            reason = 'open-vocabulary value retained unchanged; possible normalization or wrong-column role requires review'
    if field not in ('run_accession', 'study_accession') and (not is_missing_for_fill(value)):
        if not possible_onto and (not is_bio):
            possible_onto = other_ontology_matches(field, value, ontologies, cello)
        if is_bio and (not possible_onto):
            possible_onto = other_ontology_matches(field, value, ontologies, cello)
        hint = suspicious_label_matches(value, field)
        cross = [evidence_field_value for evidence_field_value in possible_onto if not {evidence_field_value, field} <= {'organ', 'biopsy_site'}]
        if cross or hint:
            status = 'REVIEW_POTENTIAL_WRONG_COLUMN'
            reason = 'possible foreign schema role: ' + ','.join(sorted(set(cross + hint)))
    if is_bio and status == 'AUTO_MAPPED' and (len(possible_onto) > 0) and any((evidence_field_value not in ('organ', 'biopsy_site') for evidence_field_value in possible_onto)):
        status = 'REVIEW_POTENTIAL_WRONG_COLUMN'
        reason = 'same value also exactly matches another ontology field'
    for target, ontology_hit in sorted(possible_onto.items()):
        if len(candidates) >= 3:
            break
        if target == field:
            continue
        candidates.append((target, ontology_hit[1], ontology_hit[0], float('nan'), float('nan'), float('nan')))
    if status in PENDING_STATUSES and (not reason):
        reason = 'unresolved or context dependent'
    first = candidates[0] if candidates else ('', '', '', float('nan'), float('nan'), float('nan'))
    distinct_contexts = len(set((json.dumps(context_example['context'], sort_keys=True) for context_example in examples)))
    context_variation = 'possible' if distinct_contexts > 1 else 'not_observed'
    result = {'review_id': item_id(field, value), 'review_kind': 'VALUE', 'context_signature': '', 'source_evidence_field': '', 'source_evidence_value': '', 'source_column': field, 'original_value': value, 'occurrences': int(occurrences), 'distinct_runs': int(occurrences), 'status': status, 'reason': reason, 'mapping_method': method, 'result_value': resultvalue, 'result_code': code, 'candidate_1_field': first[0], 'candidate_1_value': first[1], 'candidate_1_code': first[2], 'candidate_1_bond_prob': first[3], 'candidate_1_cosine': first[4], 'candidate_1_lexical': first[5], 'suggested_target_columns': '; '.join(sorted(set(hint) | set(possible_onto))), 'possible_other_fields': '; '.join(sorted(possible_onto)), 'context_variation': context_variation, 'original_code_examples': '; '.join(sorted({context_example['context'].get('original_input_code', '') for context_example in examples if context_example['context'].get('original_input_code', '')})), 'example_run_accessions': '; '.join((context_example['run_accession'] for context_example in examples)), 'example_study_accessions': '; '.join((context_example['study_accession'] for context_example in examples)), 'example_contexts_json': json.dumps([context_example['context'] for context_example in examples], ensure_ascii=False), 'decision': '', 'decision_target_column': '', 'decision_value': '', 'decision_code': '', 'decision_scope': '', 'decision_evidence': '', 'raw_sra_sample_example_1': str(examples[0]['context'].get('raw_sra_sample_fields', '')) if len(examples) >= 1 else '', 'raw_sra_sample_example_2': str(examples[1]['context'].get('raw_sra_sample_fields', '')) if len(examples) >= 2 else '', 'raw_sra_sample_example_3': str(examples[2]['context'].get('raw_sra_sample_fields', '')) if len(examples) >= 3 else '', 'raw_sra_found': any((bool(context_example['context'].get('raw_sra_source_file', '')) for context_example in examples)), 'raw_sra_flag_examples': '; '.join(sorted({evidence_field_value for context_example in examples for evidence_field_value in str(context_example['context'].get('raw_sra_evidence_flags', '')).split('; ') if evidence_field_value})), 'review_priority': 'HIGH' if status == 'REVIEW_POTENTIAL_WRONG_COLUMN' else 'MEDIUM' if status in PENDING_STATUSES else '', 'candidate_2_field': candidates[1][0] if len(candidates) > 1 else '', 'candidate_2_value': candidates[1][1] if len(candidates) > 1 else '', 'candidate_2_code': candidates[1][2] if len(candidates) > 1 else '', 'candidate_3_field': candidates[2][0] if len(candidates) > 2 else '', 'candidate_3_value': candidates[2][1] if len(candidates) > 2 else '', 'candidate_3_code': candidates[2][2] if len(candidates) > 2 else ''}
    return result

#collect inferences for review
def build_inference_review(metadata, original, ontologies, cello, normalization_options):
    groups = {}
    lookup = {}

    #flag an inference for review
    def flag(row_indices, target, evidence_field, evidence_value, proposed_value, proposed_code, reason, scope='CONTEXT'):
        origin = str(original.at[row_indices, target])
        evidence_value = norm_space(evidence_value)
        key = (target, origin, evidence_field, evidence_value, proposed_value, proposed_code, reason)
        record = groups.get(key)
        if record is None:
            record_identifier = hashlib.sha256(('INFER\x00' + '\x00'.join(key)).encode()).hexdigest()[:24]
            record = {'review_id': record_identifier, 'review_kind': 'INFERENCE', 'context_signature': '|'.join([evidence_field, evidence_value, reason]), 'source_evidence_field': evidence_field, 'source_evidence_value': evidence_value, 'source_column': target, 'original_value': origin, 'occurrences': 0, 'distinct_runs': 0, 'status': 'REVIEW_CONFLICT' if reason.startswith('conflict') else 'REVIEW_UNMAPPED', 'reason': reason, 'mapping_method': 'proposed_from_other_field', 'result_value': str(metadata.at[row_indices, target]), 'result_code': '', 'candidate_1_field': target, 'candidate_1_value': proposed_value, 'candidate_1_code': proposed_code, 'candidate_1_bond_prob': '', 'candidate_1_cosine': '', 'candidate_1_lexical': '', 'suggested_target_columns': target, 'possible_other_fields': evidence_field, 'context_variation': 'context-specific', 'original_code_examples': '', 'example_run_accessions': '', 'example_study_accessions': '', 'example_contexts_json': '', 'decision': '', 'decision_target_column': '', 'decision_value': '', 'decision_code': '', 'decision_scope': '', 'decision_evidence': '', 'raw_sra_sample_example_1': str(original.at[row_indices, '__raw_sra_context'])[:1700] if '__raw_sra_context' in original.columns else '', 'raw_sra_sample_example_2': '', 'raw_sra_sample_example_3': '', 'raw_sra_found': bool(original.at[row_indices, '__raw_sra_source']) if '__raw_sra_source' in original.columns else False, 'raw_sra_flag_examples': '; '.join(sorted(raw_sample_flags(str(original.at[row_indices, '__raw_sra_context'])))) if '__raw_sra_context' in original.columns else '', 'review_priority': 'HIGH' if reason.startswith('conflict') or reason.startswith('raw_') else 'MEDIUM', 'candidate_2_field': '', 'candidate_2_value': '', 'candidate_2_code': '', 'candidate_3_field': '', 'candidate_3_value': '', 'candidate_3_code': ''}
            groups[key] = record
            lookup[record_identifier] = []
        record['occurrences'] += 1
        record['distinct_runs'] += 1
        record_identifier = record['review_id']
        if len(lookup[record_identifier]) < 500000:
            lookup[record_identifier].append((str(metadata.at[row_indices, 'run_accession']), str(metadata.at[row_indices, 'study_accession']), reason))
        if record['occurrences'] <= normalization_options.contexts_per_value:
            samples = json.loads(record['example_contexts_json'] or '[]')
            samples.append({'run_accession': str(metadata.at[row_indices, 'run_accession']), 'study_accession': str(metadata.at[row_indices, 'study_accession']), 'biopsy_site': str(metadata.at[row_indices, 'biopsy_site']), 'biopsy_type': str(metadata.at[row_indices, 'biopsy_type']), 'cell_line': str(metadata.at[row_indices, 'cell_line']), 'cell_type': str(metadata.at[row_indices, 'cell_type']), 'disease': str(metadata.at[row_indices, 'disease']), 'organ': str(metadata.at[row_indices, 'organ']), 'is_cancer': str(metadata.at[row_indices, 'is_cancer'])})
            record['example_contexts_json'] = json.dumps(samples, ensure_ascii=False)
            if record['occurrences'] <= 3 and '__raw_sra_context' in original.columns:
                record['raw_sra_sample_example_' + str(record['occurrences'])] = str(original.at[row_indices, '__raw_sra_context'])[:1700]
            record['example_run_accessions'] = '; '.join((sample_example['run_accession'] for sample_example in samples))
            record['example_study_accessions'] = '; '.join((sample_example['study_accession'] for sample_example in samples))
    for row_indices in metadata.index:
        organ_empty = is_missing_for_fill(metadata.at[row_indices, 'organ'])
        biopsy_site_value = str(metadata.at[row_indices, 'biopsy_site'])
        biopsy_type_value = norm_text(metadata.at[row_indices, 'biopsy_type'])
        if organ_empty and biopsy_type_value != 'metastasis':
            codes = [input_value for input_value in _code_components(str(metadata.at[row_indices, 'bs_uberon_code'])) if input_value in ontologies['organ'].code_to_idx]
            if len(codes) == 1:
                concept = ontologies['organ'].concept(codes[0])
                if concept and (not re.search('(?i)\\b(?:tumou?r|metastatic|lesion|neoplasm|cancer)\\b', biopsy_site_value)):
                    flag(row_indices, 'organ', 'biopsy_site', biopsy_site_value, concept.label, concept.code, 'possible_organ_from_sampled_site')
        if is_missing_for_fill(metadata.at[row_indices, 'biopsy_type']) and norm_text(biopsy_site_value) in {'blood', 'peripheral blood', 'whole blood', 'cord blood', 'pbmc', 'pbmcs'}:
            flag(row_indices, 'biopsy_type', 'biopsy_site', biopsy_site_value, 'blood', '', 'possible_blood_sample')
        if is_missing_for_fill(metadata.at[row_indices, 'is_cancer']) and biopsy_type_value == 'metastasis':
            flag(row_indices, 'is_cancer', 'biopsy_type', 'metastasis', 'true', '', 'possible_malignant_metastatic_material')
        if is_missing_for_fill(metadata.at[row_indices, 'treatment']) and (not is_missing_for_fill(metadata.at[row_indices, 'treatment_time'])):
            flag(row_indices, 'treatment', 'treatment_time', str(metadata.at[row_indices, 'treatment_time']), '', '', 'conflict_treatment_time_without_treatment')
        if is_missing_for_fill(metadata.at[row_indices, 'treatment']) and (not is_missing_for_fill(metadata.at[row_indices, 'response'])):
            flag(row_indices, 'treatment', 'response', str(metadata.at[row_indices, 'response']), '', '', 'conflict_response_without_treatment')
        raw_sample_text = str(original.at[row_indices, '__raw_sra_context']) if '__raw_sra_context' in original.columns else ''
        rawflags = raw_sample_flags(raw_sample_text)
        if 'blood_or_pbmc_mentioned' in rawflags and biopsy_type_value == 'metastasis':
            flag(row_indices, 'biopsy_type', 'raw_sra_sample', raw_sample_text[:500], '', '', 'raw_sample_blood_versus_metastasis_requires_review')
        if 'metastasis_mentioned' in rawflags and biopsy_type_value == 'blood':
            flag(row_indices, 'biopsy_type', 'raw_sra_sample', raw_sample_text[:500], '', '', 'raw_sample_metastasis_versus_blood_requires_review')
        if 'adjacent_normal_mentioned' in rawflags and norm_text(metadata.at[row_indices, 'is_cancer']) == 'true':
            flag(row_indices, 'is_cancer', 'raw_sra_sample', raw_sample_text[:500], 'false', '', 'raw_sample_adjacent_normal_vs_is_cancer_true')
        if 'single_cell_protocol_mentioned' in rawflags and norm_text(metadata.at[row_indices, 'sequencing_source']) == 'bulk':
            flag(row_indices, 'sequencing_source', 'raw_sra_sample', raw_sample_text[:500], '', '', 'raw_sra_single_cell_mention_vs_bulk_requires_review')
        cell_codes = [input_value for input_value in _code_components(str(metadata.at[row_indices, 'cellosaurus_code'])) if input_value in cello.by_code]
        if len(cell_codes) == 1:
            source_record = cello.by_code[cell_codes[0]]
            if is_missing_for_fill(metadata.at[row_indices, 'cell_type']) and source_record.cl_code in ontologies['cell_type'].code_to_idx:
                obj = ontologies['cell_type'].concept(source_record.cl_code)
                flag(row_indices, 'cell_type', 'cell_line', str(metadata.at[row_indices, 'cell_line']), obj.label, obj.code, 'possible_cell_type_from_verified_cellosaurus')
            if is_missing_for_fill(metadata.at[row_indices, 'biopsy_site']) and source_record.uberon_code in ontologies['biopsy_site'].code_to_idx:
                obj = ontologies['biopsy_site'].concept(source_record.uberon_code)
                flag(row_indices, 'biopsy_site', 'cell_line', str(metadata.at[row_indices, 'cell_line']), obj.label, obj.code, 'possible_biopsy_site_from_cellosaurus')
    rows = list(groups.values())
    print(f'[INFER AUDIT] distinct context-aware tasks={len(rows):,}', flush=True)
    return (rows, lookup)

#build normalization audit tables
def build_audits(normalized_metadata, original, mappings, ontologies, cello, normalization_options):
    inventories = []
    pending = []
    dirpath = Path(normalization_options.output_dir)
    for field in TEXT_FIELDS:
        print('[AUDIT]', field, flush=True)
        annotation_summary = annotated_counts_and_examples(normalized_metadata, original, field, field in BIO, limit=normalization_options.contexts_per_value, whole_matcher=(lambda input_value: cello.exact_match(input_value) is not None) if field == 'cell_line' else None)
        counts = annotation_summary[0]
        examples = annotation_summary[1]
        del annotation_summary
        for value, occurrences in sorted(counts.items(), key=lambda count_item: (-count_item[1], count_item[0])):
            row = _inventory_record(field, value, occurrences, examples.get(value, []), mappings, ontologies, cello, normalization_options)
            inventories.append(row)
            if row['status'] in PENDING_STATUSES:
                pending.append(row)
        del counts, examples
    inventory = pandas.DataFrame(inventories, columns=REVIEW_COLS)
    if inventory.duplicated(['source_column', 'original_value']).any():
        raise AssertionError('Duplicate source-column / original-value pairs in inventory')
    inventory.to_csv(dirpath / 'all_distinct_values_inventory.csv.gz', index=False, compression='gzip')
    review_data = build_inference_review(normalized_metadata, original, ontologies, cello, normalization_options)
    inference_rows = review_data[0]
    inference_runs = review_data[1]
    del review_data
    pending.extend(inference_rows)
    pending_reviews = pandas.DataFrame(pending, columns=REVIEW_COLS)
    if pending_reviews.duplicated().any():
        raise AssertionError('Fully duplicate decision rows')
    if pending_reviews['review_id'].duplicated().any():
        raise AssertionError('Duplicate review_id in decision queue')
    pending_reviews.to_csv(dirpath / 'decisions_pending.csv.gz', index=False, compression='gzip')
    pandas.DataFrame(inference_rows, columns=REVIEW_COLS).to_csv(dirpath / 'inference_decisions_pending.csv.gz', index=False, compression='gzip')
    print(f'[AUDIT] {len(inventory):,} distinct field/value pairs; {len(pending_reviews):,} pending decisions', flush=True)
    if normalization_options.write_occurrences:
        value_tasks = pending_reviews.loc[pending_reviews.review_kind == 'VALUE']
        pending_by_field = {field_name_value: set(value_tasks.loc[value_tasks.source_column == field_name_value, 'original_value']) for field_name_value in TEXT_FIELDS}
        occ_path = dirpath / 'pending_review_occurrences.csv.gz'
        with gzip.open(occ_path, 'wt', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['review_id', 'run_accession', 'source_column', 'original_value', 'study_accession'])
            for field in TEXT_FIELDS:
                allowed = pending_by_field.get(field, set())
                if not allowed:
                    continue
                occurrence_count = 0
                for run, study, annotation_value in zip(original['run_accession'].astype(str), original['study_accession'].astype(str), original[field].astype(str)):
                    parts = _split_field_components(field, annotation_value, (lambda input_value: cello.exact_match(input_value) is not None) if field == 'cell_line' else None) if field in BIO else [annotation_value]
                    for part in set(map(norm_space, parts)):
                        if part in allowed:
                            writer.writerow([item_id(field, part), run, field, part, study])
                            occurrence_count += 1
                print(f'[OCCURRENCES] {field}={occurrence_count:,}', flush=True)
            infer_by_id = {inference_record['review_id']: inference_record for inference_record in inference_rows}
            for review_id, items in inference_runs.items():
                row = infer_by_id[review_id]
                for run, study, reason in items:
                    writer.writerow([review_id, run, row['source_column'], row['original_value'], study])
    return (inventory, pending_reviews)

#validate normalized biological fields
def validate_stage1_output(metadata, original, ontologies, cello, pending):
    if not metadata['run_accession'].is_unique or len(metadata) != len(original):
        raise AssertionError('Missing or duplicated run accessions after Stage 1')
    if not metadata['run_accession'].equals(original['run_accession']):
        raise AssertionError('Run accessions or ordering changed unexpectedly')
    for field, code_col in CODE_FOR.items():
        for value, code_value in metadata[[field, code_col]].itertuples(index=False, name=None):
            pieces = _split_field_components(field, value, (lambda input_value: cello.exact_match(input_value) is not None) if field == 'cell_line' else None)
            codes = _code_components(code_value)
            if not pieces:
                pieces = ['unknown']
            if len(pieces) != len(codes):
                raise AssertionError(f'Misaligned ontology labels/codes in {field}: {value!r}, {code_value!r}')
            known = cello.by_code if field == 'cell_line' else ontologies[field].code_to_idx
            for code in codes:
                if not is_unknown(code) and code not in known:
                    raise AssertionError(f'Invalid {field} code: {code}')
    if not pending['review_id'].is_unique or pending.duplicated().any():
        raise AssertionError('Duplicate decision review rows')
    for column_name in ['run_accession', 'study_accession']:
        if not metadata[column_name].astype(str).equals(original[column_name].astype(str)):
            raise AssertionError('Immutable identifier changed: ' + column_name)
    print('[CHECKS] identifiers, aligned codes, ontology existence, decision uniqueness verified', flush=True)
HLIB_HYBRID_SELECTION_PATTERNS = [re.compile('\\btruseq\\s+rna\\s+access\\b', re.I), re.compile('\\brna\\s+access\\s+(library|lib|prep|kit|protocol)?\\b', re.I), re.compile('\\bexome\\s+capture\\b', re.I), re.compile('\\bexome\\s+enrichment\\b', re.I), re.compile('\\brna\\s+exome\\b', re.I), re.compile('\\bhybrid\\s+capture\\b', re.I), re.compile('\\bhybridization\\s+capture\\b', re.I), re.compile('\\btarget\\s+enrichment\\b', re.I), re.compile('\\btargeted\\s+enrichment\\b', re.I), re.compile('\\btargeted\\s+capture\\b', re.I), re.compile('\\bsureselect\\b', re.I)]
HLIB_POLYA_PATTERNS = [re.compile('\\btruseq\\s+stranded\\s+mrna\\b', re.I), re.compile('\\btruseq\\s+mrna\\b', re.I), re.compile('\\bnugen\\s+universal\\s+plus\\s+mrna[- ]?seq\\b', re.I), re.compile('\\bmrna[- ]?seq\\b', re.I), re.compile('\\bmrna\\s+sequencing\\b', re.I), re.compile('\\bmrna\\s+library\\b', re.I), re.compile('\\bmrna\\s+library\\s+prep\\b', re.I), re.compile('\\bmrna\\s+sample\\s+prep\\b', re.I), re.compile('\\bpoly\\s*[-+]?\\s*a\\b', re.I), re.compile('\\bpoly\\s*\\(?a\\)?\\s+rna\\b', re.I), re.compile('\\bpoly\\s*\\(?a\\)?\\s+selection\\b', re.I), re.compile('\\bpoly\\s*\\(?a\\)?\\s+selected\\b', re.I), re.compile('\\bpolyadenylated\\b', re.I)]
HLIB_SMALL_RNA_PATTERNS = [re.compile('\\btruseq\\s+small\\s+rna\\b', re.I), re.compile('\\bnebnext\\s+.*small\\s+rna\\b', re.I), re.compile('\\bsmall\\s+rna[- ]?seq\\b', re.I), re.compile('\\bsmall\\s+rna\\s+sequencing\\b', re.I), re.compile('\\bsmall\\s+rna\\s+(library|lib|prep|kit|protocol)\\b', re.I), re.compile('\\bmirna[- ]?seq\\b', re.I), re.compile('\\bmicrorna[- ]?seq\\b', re.I), re.compile('\\bmirna\\s+sequencing\\b', re.I), re.compile('\\bmicrorna\\s+sequencing\\b', re.I), re.compile('\\bmirna\\s+(library|lib|prep|kit|protocol)\\b', re.I), re.compile('\\bmicrorna\\s+(library|lib|prep|kit|protocol)\\b', re.I)]
HLIB_INVERSE_RRNA_PATTERNS = [re.compile('\\binverse\\s+rrna\\b', re.I), re.compile('\\bribo[- ]?zero\\b', re.I), re.compile('\\bribominus\\b', re.I), re.compile('\\brrna\\s+depletion\\b', re.I), re.compile('\\brrna[- ]?depleted\\b', re.I), re.compile('\\brrna\\s+removal\\b', re.I), re.compile('\\brrna\\s+reduction\\b', re.I), re.compile('\\bdepletion\\s+of\\s+rrna\\b', re.I), re.compile('\\bdepletion\\s+of\\s+ribosomal\\s+rna\\b', re.I), re.compile('\\bribosomal\\s+rna\\s+depletion\\b', re.I), re.compile('\\bribosomal\\s+rna[- ]?depleted\\b', re.I), re.compile('\\bribosomal\\s+rna\\s+removal\\b', re.I), re.compile('\\bribosomal\\s+rna\\s+reduction\\b', re.I), re.compile('\\bribosomal\\s+depletion\\b', re.I), re.compile('\\bribo[- ]?depletion\\b', re.I), re.compile('\\bribodepletion\\b', re.I), re.compile('\\bfastselect\\s+rrna\\b', re.I), re.compile('\\bnebnext\\s+rrna\\s+depletion\\b', re.I)]
HLIB_TOTAL_RNA_PATTERNS = [re.compile('\\btruseq\\s+stranded\\s+total\\s+rna\\b', re.I), re.compile('\\btruseq\\s+total\\s+rna\\b', re.I)]
HSEQ_DROPLET_VALUE = 'single_cell_droplet_like'
HSEQ_PLATE_VALUE = 'single_cell_plate_like'
HSEQ_UNKNOWN_VALUE = 'single_cell_unknown'
HSEQ_NON_ALNUM_RE = re.compile('[^0-9a-zA-Z]+')
HSEQ_SPACE_RE = re.compile('\\s+')

#remove accents and capitalization
def HSEQ_strip_accents_lower(input_value: Any) -> str:
    if input_value is None:
        return ''
    cleaned_text = str(input_value)
    cleaned_text = unicodedata.normalize('NFKD', cleaned_text)
    cleaned_text = ''.join((character for character in cleaned_text if not unicodedata.combining(character)))
    return cleaned_text.lower()

#prepare searchable protocol text
def HSEQ_normalize_search_text(input_value: Any) -> str:
    cleaned_text = HSEQ_strip_accents_lower(input_value)
    cleaned_text = cleaned_text.replace('+', ' positive ')
    cleaned_text = cleaned_text.replace('&', ' and ')
    cleaned_text = HSEQ_NON_ALNUM_RE.sub(' ', cleaned_text)
    cleaned_text = HSEQ_SPACE_RE.sub(' ', cleaned_text).strip()
    return cleaned_text

#collect protocol evidence
def HSEQ_make_metadata_search_text(row: Dict[str, Any]) -> str:
    values = []
    for value in row.values():
        if value is None:
            continue
        value = str(value).strip()
        if value:
            values.append(value)
    return HSEQ_normalize_search_text(' '.join(values))
HSEQ_DROPLET_STRONG_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [('10x', re.compile('\\b10\\s*x\\b')), ('10x_genomics', re.compile('\\b10\\s*x\\s+genomics\\b')), ('chromium', re.compile('\\bchromium\\b')), ('cell_ranger', re.compile('\\bcell\\s*ranger\\b|\\bcellranger\\b')), ('gem', re.compile('\\bgem\\s*well\\b|\\bgem\\s*group\\b|\\bgemcode\\b|\\bgem\\s*code\\b|\\bgel\\s*bead\\b|\\bgem\\b')), ('droplet', re.compile('\\bdroplet(s)?\\b')), ('drop_seq', re.compile('\\bdrop\\s*seq\\b|\\bdropseq\\b')), ('indrop', re.compile('\\bin\\s*drop(s)?\\b|\\bindrop(s)?\\b')), ('seq_well_or_microwell', re.compile('\\bseq\\s*well\\b|\\bseqwell\\b|\\bmicrowell(s)?\\b'))]
HSEQ_DROPLET_SUPPORT_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [('umi', re.compile('\\bumi(s)?\\b|\\bunique\\s+molecular\\s+identifier(s)?\\b')), ('cell_barcode', re.compile('\\bcell(ular)?\\s+barcode(s)?\\b|\\bsingle\\s+cell\\s+barcode(s)?\\b|\\bbarcode(d)?\\s+cell(s)?\\b'))]
HSEQ_PLATE_STRONG_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [('smart_seq', re.compile('\\bsmart\\s*seq\\s*[234]?\\b|\\bsmartseq[234]?\\b')), ('smarter', re.compile('\\bsmarter\\b|\\bsmart\\s*er\\b')), ('fluidigm_c1', re.compile('\\bfluidigm\\b|\\bfluidigm\\s+c1\\b|\\bc1\\s+single\\s+cell\\b|\\bc1\\s+system\\b')), ('explicit_96_384_well', re.compile('\\b96\\s*well\\b|\\b384\\s*well\\b|\\b1536\\s*well\\b|\\b96\\s*well\\s*plate\\b|\\b384\\s*well\\s*plate\\b')), ('single_cell_per_well', re.compile('\\bsingle\\s+cell\\s+per\\s+well\\b|\\bone\\s+cell\\s+per\\s+well\\b|\\bindividual\\s+cell\\s+per\\s+well\\b')), ('sorted_into_plate_or_well', re.compile('\\b(sort(ed|ing)?|deposit(ed|ion)?|dispens(ed|ing)?)\\s+(single\\s+)?cell(s)?\\s+(into|in|to)\\s+(a\\s+)?(96\\s+well|384\\s+well|1536\\s+well|well|plate|well\\s+plate)\\b')), ('plate_based_single_cell', re.compile('\\bplate\\s+based\\s+single\\s+cell\\b|\\bplate\\s+based\\s+scrna\\b|\\bplate\\s+based\\s+rna\\s+seq\\b'))]
HSEQ_PLATE_SUPPORT_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [('facs_or_sorting', re.compile('\\bfacs\\b|\\bfluorescence\\s+activated\\s+cell\\s+sorting\\b|\\bflow\\s+cytometry\\b|\\bcell\\s+sorting\\b|\\bsorted\\s+single\\s+cell(s)?\\b|\\bsingle\\s+cell\\s+sorted\\b|\\bindex\\s+sorting\\b')), ('plate_word', re.compile('\\bplate\\b|\\bplate\\s*based\\b')), ('well_word', re.compile('\\bwell\\b|\\bwell\\s*plate\\b|\\bmulti\\s*well\\b')), ('well_position', re.compile('\\b[a-h](0[1-9]|1[0-2])\\b')), ('individual_cell', re.compile('\\bone\\s+cell\\b|\\bindividual\\s+cell(s)?\\b')), ('nextera_xt', re.compile('\\bnextera\\s+xt\\b')), ('picopure', re.compile('\\bpicopure\\b')), ('clontech_takara', re.compile('\\bclontech\\b|\\btakara\\b')), ('cell_index_pattern', re.compile('\\bcell[_\\s-]*0*[0-9]{1,4}\\b|\\bsingle\\s+cell\\s+0*[0-9]{1,4}\\b|\\bsc[_\\s-]?0*[0-9]{1,4}\\b'))]

#find matching protocol patterns
def HSEQ_pattern_hits(text: str, patterns: List[Tuple[str, re.Pattern[str]]]) -> List[str]:
    hits = []
    for name, regex in patterns:
        if regex.search(text):
            hits.append(name)
    return hits

#check plate protocol evidence
def HSEQ_has_plate_support_combo(plate_support_hits: Set[str]) -> bool:
    support_without_cell_index = set(plate_support_hits) - {'cell_index_pattern'}
    has_sort_or_kit = bool(support_without_cell_index & {'facs_or_sorting', 'nextera_xt', 'picopure', 'clontech_takara'})
    has_plate_or_well_context = bool(support_without_cell_index & {'plate_word', 'well_word', 'well_position', 'individual_cell'})
    return has_sort_or_kit and has_plate_or_well_context

#classify single cell protocol
def HSEQ_classify_hits(metadata_found: bool, droplet_strong_hits: Set[str], droplet_support_hits: Set[str], plate_strong_hits: Set[str], plate_support_hits: Set[str]) -> Dict[str, Any]:
    if not metadata_found:
        return {'new_sequencing_source': HSEQ_UNKNOWN_VALUE, 'status': 'single_cell_unknown_metadata_not_found', 'decision_reason': 'run_accession not found in metadata files', 'conflict_droplet_and_plate': False, 'conflict_strong_droplet_and_plate': False}
    has_strong_droplet = len(droplet_strong_hits) > 0
    has_droplet_support = len(droplet_support_hits) > 0
    has_strong_plate = len(plate_strong_hits) > 0
    has_plate_support = len(plate_support_hits) > 0
    has_any_droplet = has_strong_droplet or has_droplet_support
    has_any_plate = has_strong_plate or has_plate_support
    conflict_any = has_any_droplet and has_any_plate
    conflict_strong = has_strong_droplet and has_strong_plate
    if conflict_strong:
        return {'new_sequencing_source': HSEQ_UNKNOWN_VALUE, 'status': 'single_cell_unknown_conflicting_strong_keywords', 'decision_reason': 'both strong droplet-like and strong plate-like keywords found', 'conflict_droplet_and_plate': conflict_any, 'conflict_strong_droplet_and_plate': conflict_strong}
    if has_strong_droplet:
        return {'new_sequencing_source': HSEQ_DROPLET_VALUE, 'status': 'classified_droplet_like', 'decision_reason': 'strong droplet-like keyword found', 'conflict_droplet_and_plate': conflict_any, 'conflict_strong_droplet_and_plate': conflict_strong}
    if has_strong_plate:
        return {'new_sequencing_source': HSEQ_PLATE_VALUE, 'status': 'classified_plate_like', 'decision_reason': 'strong plate-like keyword found', 'conflict_droplet_and_plate': conflict_any, 'conflict_strong_droplet_and_plate': conflict_strong}
    if HSEQ_has_plate_support_combo(plate_support_hits):
        return {'new_sequencing_source': HSEQ_PLATE_VALUE, 'status': 'classified_plate_like', 'decision_reason': 'combined weak plate-like evidence found; no strong droplet keyword found', 'conflict_droplet_and_plate': conflict_any, 'conflict_strong_droplet_and_plate': conflict_strong}
    return {'new_sequencing_source': HSEQ_UNKNOWN_VALUE, 'status': 'single_cell_unknown_no_strong_keyword', 'decision_reason': 'metadata found but no strict droplet-like or plate-like evidence found', 'conflict_droplet_and_plate': conflict_any, 'conflict_strong_droplet_and_plate': conflict_strong}
_HLIB_GROUPS = [('hybrid selection', HLIB_HYBRID_SELECTION_PATTERNS), ('polyA', HLIB_POLYA_PATTERNS), ('small RNA', HLIB_SMALL_RNA_PATTERNS), ('inverse rRNA', HLIB_INVERSE_RRNA_PATTERNS), ('total RNA', HLIB_TOTAL_RNA_PATTERNS)]
_HLIB_FAST = [(name, re.compile('|'.join(('(?:' + release_file.pattern + ')' for release_file in search_patterns)), re.I)) for name, search_patterns in _HLIB_GROUPS]

#identify library selection
def fast_historical_library_selection(line):
    for name, search_pattern in _HLIB_FAST:
        if search_pattern.search(line):
            return name
    return 'other'

#prepare sequencing source label
def norm_source(input_value):
    cleaned_text = str(input_value).strip().casefold().replace('_', ' ').replace('-', ' ')
    return ' '.join(cleaned_text.split())

#classify raw sequencing protocol
def raw_sc_classifier(row):
    text = HSEQ_make_metadata_search_text(row)
    droplet_strong = set(HSEQ_pattern_hits(text, HSEQ_DROPLET_STRONG_PATTERNS))
    droplet_support = set(HSEQ_pattern_hits(text, HSEQ_DROPLET_SUPPORT_PATTERNS))
    plate_strong = set(HSEQ_pattern_hits(text, HSEQ_PLATE_STRONG_PATTERNS))
    plate_support = set(HSEQ_pattern_hits(text, HSEQ_PLATE_SUPPORT_PATTERNS))
    decision = HSEQ_classify_hits(True, droplet_strong, droplet_support, plate_strong, plate_support)
    new = decision['new_sequencing_source']
    if new == 'single_cell_droplet_like':
        pass
    elif new == 'single_cell_plate_like':
        pass
    elif new != 'single_cell_unknown':
        raise ValueError('Unexpected historical sequencing_source result ' + new)
    return (new, decision['status'], ';'.join(sorted(droplet_strong)), ';'.join(sorted(plate_strong)))

#standardize sequencing source
def canonical_source(raw):
    cleaned_text = norm_source(raw)
    if cleaned_text in ('single cell', 'singlecell', 'scrna seq', 'single cell unknown'):
        return 'single_cell_unknown'
    if cleaned_text in ('single cell droplet like', 'single cell droplet'):
        return 'single_cell_droplet_like'
    if cleaned_text in ('single cell plate like', 'single cell plate'):
        return 'single_cell_plate_like'
    if cleaned_text in ('bulk', 'spatial', 'unknown'):
        return cleaned_text
    return str(raw)

#standardize sequencing strategy
def normalize_library_strategy_value(value):
    raw = str(value)
    token = ' '.join(raw.strip().replace('_', ' ').replace('-', ' ').casefold().split())
    if token in {'rna seq', 'rna seq (transcriptomic)'}:
        return 'RNA-Seq'
    return raw

#read raw sequencing protocols
def scan_raw_technical(metadata):
    order = metadata['run_accession'].astype(str).str.strip().tolist()
    position = {run: row_index for row_index, run in enumerate(order)}
    if len(position) != len(order):
        raise RuntimeError('Duplicate run_accession detected before RAW SRA technical scan')
    run_count = len(metadata)
    original_sources = metadata['sequencing_source'].astype(str).tolist()
    wanted_sc = {row_index for row_index, annotation_value in enumerate(original_sources) if norm_source(annotation_value) in ('single cell', 'singlecell', 'scrna seq', 'single cell unknown')}
    library = [''] * run_count
    source = [canonical_source(input_value) for input_value in original_sources]
    status = [''] * run_count
    raw_found = bytearray(run_count)
    technical_audits = []
    conflicts = []
    per_file = []
    for name, raw_path in RAW_FILES.items():
        print('[RAW SRA technical]', name, str(raw_path), flush=True)
        total = 0
        hit = 0
        with (gzip.open if raw_path.suffix == '.gz' else open)(raw_path, 'rt', encoding='utf-8', errors='replace', newline='') as stream:
            reader = csv.DictReader(stream, delimiter='\t')
            if reader.fieldnames is None or 'run_accession' not in reader.fieldnames:
                raise RuntimeError('Missing run_accession in raw SRA: ' + str(raw_path))
            for record in reader:
                total += 1
                if total % 100000 == 0:
                    print(f'[RAW SRA technical] {name}: {total:,} rows scanned', flush=True)
                run = (record.get('run_accession') or '').strip()
                row_index = position.get(run)
                if row_index is None:
                    continue
                hit += 1
                raw_sample_line = '\t'.join((str(input_value or '') for input_value in record.values()))
                library_selection_value = fast_historical_library_selection(raw_sample_line)
                if raw_found[row_index]:
                    if library[row_index] != 'other' and library_selection_value != 'other' and (library[row_index] != library_selection_value):
                        conflicts.append((run, 'library_selection', library[row_index], library_selection_value, 'duplicate_specific_label_disagreement'))
                    if library[row_index] == 'other' and library_selection_value != 'other':
                        library[row_index] = library_selection_value
                else:
                    library[row_index] = library_selection_value
                raw_found[row_index] = 1
                if row_index in wanted_sc:
                    protocol_classification = raw_sc_classifier(record)
                    sequencing_label = protocol_classification[0]
                    why = protocol_classification[1]
                    droplet_evidence = protocol_classification[2]
                    plate_evidence = protocol_classification[3]
                    if 'conflicting_strong_keywords' in why:
                        conflicts.append((run, 'sequencing_source', 'droplet_strong:' + droplet_evidence, 'plate_strong:' + plate_evidence, 'conflicting_strong_droplet_plate_metadata'))
                    if status[row_index] and source[row_index] != sequencing_label:
                        conflicts.append((run, 'sequencing_source', source[row_index], sequencing_label, 'duplicate_raw_evidence_disagreement'))
                        source[row_index] = 'single_cell_unknown'
                    elif not status[row_index]:
                        source[row_index] = sequencing_label
                    status[row_index] = why
                elif source[row_index] == 'bulk':
                    pass
        per_file.append({'source': name, 'rows_scanned': total, 'matching_completed': hit})
    not_found = [order[row_index] for row_index, annotation_value in enumerate(raw_found) if not annotation_value]
    coverage = (run_count - len(not_found)) / run_count
    if coverage < MANDATORY_RAW_COVERAGE:
        raise RuntimeError(f'Raw SRA coverage {coverage:.3%}, expected 100%')
    bad = [input_value for input_value in source if input_value not in {'bulk', 'spatial', 'unknown'} | SC_LABELS]
    if bad:
        raise RuntimeError(f'Noncanonical sequencing_source values: {Counter(bad).most_common(10)}')
    metadata['library_selection'] = library
    metadata['sequencing_source'] = source
    return (metadata, {'raw_sra_coverage': coverage, 'raw_scanned': per_file, 'single_cell_rows_examined': len(wanted_sc), 'library_selection_raw_predictions': dict(Counter(library)), 'sequencing_source_predictions': dict(Counter(source))}, status, conflicts)

#record technical annotation changes
def technical_audit(original, updated, status, conflicts):
    change_counts = Counter()
    with gzip.open(BOND_OUTPUT_DIR / 'technical_changes_by_run.csv.gz', 'wt', encoding='utf-8', newline='') as handle:
        change_writer = csv.writer(handle)
        change_writer.writerow(['run_accession', 'column', 'completed_value', 'new_value', 'method', 'evidence_status'])
        for column_name in TECHNICAL_FROM_SRA:
            previous_values = original[column_name].astype(str).tolist()
            updated_values = updated[column_name].astype(str).tolist()
            for row_index, (previous_value, updated_value) in enumerate(zip(previous_values, updated_values)):
                if previous_value == updated_value:
                    continue
                change_counts[column_name, previous_value, updated_value] += 1
                change_writer.writerow([updated['run_accession'].iat[row_index], column_name, previous_value, updated_value, 'historical_raw_SRA_rule', status[row_index] if column_name == 'sequencing_source' else 'raw_SRA_full_row'])
    for previous_value, updated_value in zip(original['library_strategy'].astype(str), updated['library_strategy'].astype(str)):
        if previous_value != updated_value:
            change_counts['library_strategy', previous_value, updated_value] += 1
    with gzip.open(BOND_OUTPUT_DIR / 'technical_rule_conflicts.csv.gz', 'wt', encoding='utf-8', newline='') as output_stream:
        audit_writer = csv.writer(output_stream)
        audit_writer.writerow(['run_accession', 'column', 'first_value', 'second_value', 'reason'])
        audit_writer.writerows(conflicts)
    with (BOND_OUTPUT_DIR / 'technical_changes_aggregated.csv').open('w', encoding='utf-8', newline='') as output_stream:
        audit_writer = csv.writer(output_stream)
        audit_writer.writerow(['column', 'old_value', 'new_value', 'occurrences', 'method'])
        for (changed_column, previous_value, updated_value), occurrence_count in sorted(change_counts.items(), key=lambda previous_values: (previous_values[0][0], -previous_values[1], previous_values[0][1])):
            audit_writer.writerow([changed_column, previous_value, updated_value, occurrence_count, 'canonical_RNA-Seq_spelling' if changed_column == 'library_strategy' else 'historical_raw_SRA_rule'])
    return {'technical_changed_by_column': {column_name: int(sum((occurrence_count for (changed_column, unused_value, unused_value), occurrence_count in change_counts.items() if changed_column == column_name))) for column_name in (*TECHNICAL_FROM_SRA, *TECHNICAL_CANONICAL)}, 'raw_rule_conflicts': len(conflicts)}

#verify previous normalization files
def previous_stage1_verified(source_hashes, reference_hashes):
    manifest = OLD_STAGE1 / 'stage1_summary.json'
    previous_tables = list(OLD_STAGE1.glob('*stage1_BOND_only.csv.gz'))
    if len(previous_tables) != 1:
        return None
    old_csv = previous_tables[0]
    old_mappings = OLD_STAGE1 / 'all_ontology_mapping_decisions.csv.gz'
    if not all((previous_path.is_file() for previous_path in (manifest, old_csv, old_mappings))):
        return None
    info = json.loads(manifest.read_text(encoding='utf-8'))
    if not str(info.get('version', '')).endswith('_BOND_first_review') or info.get('rows') != 1037212:
        raise RuntimeError('Unexpected previous Stage1 provenance')
    if info.get('bond_enabled') is not True or info.get('bond_auto_nonexact') is not False:
        raise RuntimeError('Previous Stage1 BOND policy differs')
    if info.get('generative_llm_used') is not False or info.get('semimanual_normalization_dictionaries_used') is not False:
        raise RuntimeError('Previous Stage1 used additional transformations')
    prior = info.get('source_sha256', {})
    sources = [(COMPLETED_FILES['800k'], '800k_completed_metadata.csv'), (COMPLETED_FILES['200k'], '200K_completed_metadata.csv'), (RAW_FILES['800k'], '800k_metadata_sra.txt.gz'), (RAW_FILES['200k'], '200k_metadata_sra.txt.gz')]
    for path, legacy_basename in sources:
        matches = [annotation_value for key, annotation_value in prior.items() if Path(key).name == legacy_basename]
        actual = source_hashes[str(path)]
        if len(matches) != 1 or matches[0] != actual:
            raise RuntimeError('Cannot resume: previous BOND input SHA256 differs for ' + str(path) + ' (legacy ' + legacy_basename + ')')
    if info.get('reference_sha256') != reference_hashes:
        raise RuntimeError('Cannot resume: ontology reference versions have changed')
    print('[RESUME] All four source signatures, ontology SHA256 and BOND policy verified', flush=True)
    return (old_csv, old_mappings)

#reload verified biological mappings
def restore_verified_bond(metadata, prior_csv, prior_mappings, ontologies, cello):
    field_mappings = {name: {} for name in BIO}
    count_current = {name: component_counter(metadata, name, cello) for name in BIO}
    counts_seen = {name: {} for name in BIO}
    for block in pandas.read_csv(prior_mappings, dtype=str, keep_default_na=False, chunksize=75000):
        for source_record in block.to_dict('records'):
            field = source_record['source_column']
            value = source_record['original_value']
            if field not in field_mappings:
                continue
            if value in field_mappings[field]:
                raise RuntimeError('Duplicate mapped ontology entry ' + field + ': ' + value)
            try:

                #read numeric model score
                def fnum(key):
                    raw = source_record[key]
                    return float(raw) if raw.strip() else float('nan')
                mapping_result = MapResult(field=field, original=value, accepted=source_record['applied'] == 'True', method=source_record['mapping_method'], name=source_record['suggested_value'], code=source_record['suggested_code'], cosine=fnum('bond_cosine'), bond_prob=fnum('bond_probability'), margin=fnum('bond_margin'), lexical=fnum('bond_lexical'), preserve_original=source_record['text_preserved'] == 'True')
                field_mappings[field][value] = {'result': mapping_result, 'accepted': source_record['applied'] == 'True', 'why': source_record['reason'], 'cross': {}, 'occurrences': int(source_record['occurrences']), 'alternatives': []}
                counts_seen[field][value] = int(source_record['occurrences'])
            except Exception as exc:
                raise ValueError(f'Bad stored BOND mapping {field}: {value}') from exc
    for field in BIO:
        if count_current[field] != counts_seen[field]:
            missing = set(count_current[field]) ^ set(counts_seen[field])
            raise RuntimeError('BOND component inventory changed in ' + field + ': ' + str(list(missing)[:4]))
    old = pandas.read_csv(prior_csv, usecols=['run_accession'] + list(BIO) + list(CODE_FOR.values()), dtype=str, keep_default_na=False, low_memory=False)
    old = old.set_index('run_accession')
    if not old.index.is_unique:
        raise RuntimeError('Duplicate run_accession in previous Stage1 BOND output')
    old = old.reindex(metadata['run_accession'])
    if old.isna().any().any():
        raise RuntimeError('Old Stage1 run mismatch')
    return (field_mappings, old)

#compare input with cached annotations
def check_resume_matches(metadata, old_bio):
    for column_name in list(BIO) + list(CODE_FOR.values()):
        input_column = metadata[column_name].astype(str).reset_index(drop=True)
        cached_column = old_bio[column_name].astype(str).reset_index(drop=True)
        if not input_column.equals(cached_column):
            differences = input_column != cached_column
            examples = [{'run': str(metadata.iloc[mismatched_rows]['run_accession']), 'new': input_column.iloc[mismatched_rows], 'old': cached_column.iloc[mismatched_rows]} for mismatched_rows in list(differences[differences].index[:3])]
            raise RuntimeError('Reconstructed biology differs from verified Stage1 BOND ' + column_name + ': ' + str(examples))
    print('[RESUME] All five normalized biological fields and five codes reproduce prior BOND output exactly', flush=True)

#record conflicting sample evidence
def add_sra_conflicts_to_review(pending, conflicts, metadata):
    if not conflicts:
        return pending
    additions = []
    by_run = metadata.set_index('run_accession')['study_accession']
    for run, column, left, right, reason in dict.fromkeys(conflicts):
        record_identifier = hashlib.sha256(('RAW_SRA_CONFLICT\x00' + run + '\x00' + column + '\x00' + left + '\x00' + right + '\x00' + reason).encode()).hexdigest()[:24]
        if run not in by_run.index:
            raise RuntimeError('Raw conflict accession missing from output ' + run)
        source_record = {key: '' for key in REVIEW_COLS}
        source_record.update({'review_id': record_identifier, 'review_kind': 'INFERENCE', 'source_column': column, 'original_value': left, 'source_evidence_field': 'raw_sra', 'source_evidence_value': right, 'occurrences': 1, 'distinct_runs': 1, 'status': 'REVIEW_CONFLICT', 'reason': 'raw_SRA_' + reason, 'mapping_method': 'raw_SRA_rule_conflict', 'candidate_1_field': column, 'candidate_1_value': right, 'example_run_accessions': run, 'example_study_accessions': str(by_run.at[run]), 'review_priority': 'HIGH'})
        additions.append(source_record)
    newer = pandas.concat([pending, pandas.DataFrame(additions, columns=REVIEW_COLS)], ignore_index=True)
    if not newer.review_id.is_unique:
        raise RuntimeError('Duplicate review ID after adding RAW SRA conflict')
    newer.to_csv(OUTPUT_DIRECTORY / 'decisions_pending.csv.gz', index=False, compression='gzip')
    newer.loc[newer.review_kind == 'INFERENCE'].to_csv(OUTPUT_DIRECTORY / 'inference_decisions_pending.csv.gz', index=False, compression='gzip')
    with gzip.open(OUTPUT_DIRECTORY / 'pending_review_occurrences.csv.gz', 'at', encoding='utf-8', newline='') as output_stream:
        writer = csv.writer(output_stream)
        for record in additions:
            run = record['example_run_accessions']
            writer.writerow([record['review_id'], run, record['source_column'], record['original_value'], str(by_run.at[run])])
    return newer

#group pending review decisions
def audit_stage2_partitions(pending):
    folder = OUTPUT_DIRECTORY / 'llm_review'
    folder.mkdir(parents=True, exist_ok=True)
    biological = {'cell_line', 'cell_type', 'organ', 'biopsy_site', 'disease'}
    is_value = pending.review_kind.eq('VALUE')
    is_bio = pending.source_column.isin(biological)
    partitions = {'01_biological_values_pending.csv.gz': pending.loc[is_value & is_bio], '02_contextual_inferences_pending.csv.gz': pending.loc[pending.review_kind.eq('INFERENCE')], '03_other_values_deferred_stage2.csv.gz': pending.loc[is_value & ~is_bio]}
    report = {'total_pending': len(pending), 'by_column': pending.source_column.value_counts().to_dict(), 'partitions': {name: len(part) for name, part in partitions.items()}, 'occurrences_file': '../pending_review_occurrences.csv.gz', 'note': 'Decision tables rebuilt from normalized metadata'}
    for name, part in partitions.items():
        part.to_csv(folder / name, index=False, compression='gzip')
    (folder / 'INDEX.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report

#record installed package versions
def dependency_versions():
    results = {}
    for package in ('pandas', 'numpy', 'torch', 'rdflib', 'sentence-transformers'):
        try:
            results[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            results[package] = 'not-installed'
    return results

#run biological normalization
def stage1_main(arguments_given, completed_paths):
    global OUTPUT_DIRECTORY, REFERENCE_DIRECTORY, REFERENCE_MANIFEST, OLD_STAGE1
    global BOND_OUTPUT_DIR, CACHE_DIR, STAGE1_MODE, NO_BOND_CACHE, COMPLETED_FILES, RAW_FILES
    OUTPUT_DIRECTORY = arguments_given.work_dir / 'bond'
    labels = ['800k', '200k'] if len(completed_paths) == 2 else [str(path_index + 1) for path_index in range(len(completed_paths))]
    COMPLETED_FILES = dict(zip(labels, completed_paths))
    raw_labels = ['800k', '200k'] if len(arguments_given.raw) == 2 else [str(path_index + 1) for path_index in range(len(arguments_given.raw))]
    RAW_FILES = dict(zip(raw_labels, arguments_given.raw))
    REFERENCE_DIRECTORY = arguments_given.reference_dir
    REFERENCE_MANIFEST = arguments_given.reference_manifest
    historical = REFERENCE_DIRECTORY.parent / 'resource_manifest.json'
    if not historical.exists():
        candidates = list(REFERENCE_DIRECTORY.parent.glob('resource_manifest_*_hybrid.json'))
        if len(candidates) == 1:
            historical = candidates[0]
    if REFERENCE_MANIFEST is None and (historical.is_file() or arguments_given.previous_stage1):
        REFERENCE_MANIFEST = historical
    OLD_STAGE1 = arguments_given.previous_stage1
    STAGE1_MODE = arguments_given.mode
    NO_BOND_CACHE = arguments_given.no_bond_cache
    if OLD_STAGE1 and OUTPUT_DIRECTORY.resolve() == OLD_STAGE1.resolve():
        raise ValueError('Stage 1 output and previous stage must differ')
    BOND_OUTPUT_DIR = OUTPUT_DIRECTORY
    if OUTPUT_DIRECTORY.joinpath('stage1_summary.json').exists() and (not arguments_given.overwrite):
        raise RuntimeError('Stage 1 already finished in this directory. Use --overwrite to repeat it.')
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    normalization_options = SimpleNamespace(output_dir=str(OUTPUT_DIRECTORY), contexts_per_value=CONTEXTS_PER_VALUE, write_occurrences=True, no_bond=False, bond_auto=RUN_BOND_AUTOMATIC_NONEXACT)
    print('[START] BOND mode=' + STAGE1_MODE + ' ' + now_iso(), flush=True)
    for item in (*completed_paths, *arguments_given.raw, *([REFERENCE_MANIFEST] if REFERENCE_MANIFEST else [])):
        if not item.is_file():
            raise FileNotFoundError(item)
    global SOURCE_FINGERPRINTS
    SOURCE_FINGERPRINTS = {str(path): sha256_file(path) for path in (*completed_paths, *arguments_given.raw)}
    metadata = read_preliminary_input(normalization_options)
    if metadata.empty or (arguments_given.expected_runs is not None and len(metadata) != arguments_given.expected_runs):
        raise RuntimeError('Unexpected number of completed human RNAseq runs; requires explicit dataset audit')
    context_data = attach_raw_sra_context(metadata, OUTPUT_DIRECTORY)
    metadata = context_data[0]
    raw_evidence = context_data[1]
    del context_data
    original = metadata.copy(deep=True)
    for field in TEXT_FIELDS:
        original[field] = original[field].fillna('').astype(str)
    reference_data = setup_references(normalization_options)
    ontologies = reference_data[0][0]
    cello = reference_data[0][1]
    manifest = reference_data[1]
    fingerprint = reference_data[2]
    del reference_data
    reference_sha = {lookup_key: annotation_value['sha256'] for lookup_key, annotation_value in manifest.items()}
    old = None
    mappings = None
    selected_mode = 'fresh'
    if OLD_STAGE1 and STAGE1_MODE in ('auto', 'resume'):
        old = previous_stage1_verified(SOURCE_FINGERPRINTS, reference_sha)
        if old is None and STAGE1_MODE == 'resume':
            raise RuntimeError('No previous verified Stage1 to resume. Use --mode fresh')
    if old is not None and any((original[field].str.contains('\\*(?=\\s*(?:;|$))').any() for field in ('organ', 'disease', 'cell_type'))):
        print('Recomputing BOND mappings to resolve Cellosaurus-marked terms', flush=True)
        old = None
    if old is not None:
        cached_annotations = restore_verified_bond(original, old[0], old[1], ontologies, cello)
        mappings = cached_annotations[0]
        old_bio = cached_annotations[1]
        del cached_annotations
        shutil.copy2(old[1], OUTPUT_DIRECTORY / 'all_ontology_mapping_decisions.csv.gz')
        selected_mode = 'verified_previous_bond'
    else:
        if RUN_BOND and (SentenceTransformer is None or CrossEncoder is None):
            raise RuntimeError('sentence-transformers is required for fresh BOND mode')
        if RUN_BOND and (not torch.cuda.is_available()):
            print('[WARNING] No CUDA GPU: BOND will be slow', flush=True)
        mappings = build_bio_mappings(original, ontologies, cello, normalization_options, fingerprint)
    metadata = normalize_output(metadata, mappings, normalization_options)
    if old is not None:
        check_resume_matches(metadata, old_bio)
    technical_results = scan_raw_technical(metadata)
    metadata = technical_results[0]
    techsummary = technical_results[1]
    status = technical_results[2]
    conflicts = technical_results[3]
    del technical_results
    audit_original = original.copy(deep=False)
    for column_name in ('library_selection', 'sequencing_source', 'library_strategy'):
        audit_original[column_name] = metadata[column_name]
    audit_tables = build_audits(metadata, audit_original, mappings, ontologies, cello, normalization_options)
    inventory = audit_tables[0]
    pending = audit_tables[1]
    del audit_tables
    pending = add_sra_conflicts_to_review(pending, conflicts, metadata)
    llm_index = audit_stage2_partitions(pending)
    validate_stage1_output(metadata, original, ontologies, cello, pending)
    for column_name in UNCHANGED_INPUT_FIELDS:
        if not original[column_name].equals(metadata[column_name]):
            raise AssertionError('Stage1 unexpectedly changed protected/source column ' + column_name)
    if len(CORE_FIELDS) != 25 or 'localization' in CORE_FIELDS:
        raise AssertionError('Scientific schema invalid')
    output = OUTPUT_DIRECTORY / 'stage1_normalized_metadata.csv.gz'
    temporary_result = Path(str(output) + '.partial')
    metadata[CORE_FIELDS].sort_values('run_accession', kind='stable').to_csv(temporary_result, index=False, compression='gzip')
    os.replace(temporary_result, output)
    if pandas.read_csv(output, nrows=0).columns.tolist() != CORE_FIELDS:
        raise AssertionError('Saved scientific CSV schema mismatch')
    techaudit = technical_audit(original, metadata, status, conflicts)
    merged_changes = []
    for field in INPUT_COLUMNS:
        before = original[field].astype(str)
        after = metadata[field].astype(str)
        mask = before.ne(after)
        if not mask.any():
            continue
        pairs = pandas.DataFrame({'old_value': before[mask].to_numpy(), 'new_value': after[mask].to_numpy()})
        counts = pairs.value_counts(dropna=False)
        method = 'historical_raw_SRA_rule' if field in ('sequencing_source', 'library_selection') else 'canonical_RNA-Seq_spelling' if field == 'library_strategy' else 'BOND_safe_exact_mapping'
        for (previous_strategy, normalized_strategy), count_value in counts.items():
            merged_changes.append((field, previous_strategy, normalized_strategy, method, int(count_value)))
    pandas.DataFrame(merged_changes, columns=['column', 'old_value', 'new_value', 'reason', 'occurrences']).to_csv(OUTPUT_DIRECTORY / 'automatic_changes_by_unique_value.csv.gz', index=False, compression='gzip')
    original[CORE_FIELDS].to_csv(OUTPUT_DIRECTORY / 'raw_pre_stage1_snapshot.csv.gz', index=False, compression='gzip')
    bio_conflicts = []
    for field, code_column in CODE_FOR.items():
        before = original[code_column].astype(str)
        after = metadata[code_column].astype(str)
        mask = (before != after) & ~before.str.casefold().isin(UNKNOWN_TOKENS)
        if mask.any():
            rows = pandas.DataFrame({'source_value': original.loc[mask, field], 'input_code': before[mask], 'recomputed_code': after[mask]}).value_counts(dropna=False).reset_index(name='occurrences')
            rows.insert(0, 'source_column', field)
            bio_conflicts.append(rows)
    fields = ['source_column', 'source_value', 'input_code', 'recomputed_code', 'occurrences']
    (pandas.concat(bio_conflicts, ignore_index=True) if bio_conflicts else pandas.DataFrame(columns=fields)).to_csv(OUTPUT_DIRECTORY / 'untrusted_input_codes_audit.csv.gz', index=False, compression='gzip')
    summary = {'rows': len(metadata), 'source_sha256': SOURCE_FINGERPRINTS, 'reference_sha256': reference_sha, 'created_utc': now_iso(), 'mode_requested': STAGE1_MODE, 'bond_mode_used': selected_mode, 'bond_auto_nonexact': RUN_BOND_AUTOMATIC_NONEXACT, 'bond_enabled': RUN_BOND, 'generative_llm_used': False, 'Cellosaurus_propagation_applied': False, 'protected_fields_unchanged': list(PROTECTED_FIELDS), 'final_columns': CORE_FIELDS, 'raw_sra_evidence': raw_evidence, 'distinct_field_value_pairs': len(inventory), 'pending_decisions': len(pending), 'llm_review': llm_index, 'technical': techsummary, 'technical_audits': techaudit, 'output_sha256': sha256_file(output), 'script_sha256': sha256_file(Path(__file__)), 'previous_bond_output_sha256': sha256_file(old[0]) if old is not None else None, 'previous_bond_mapping_sha256': sha256_file(old[1]) if old is not None else None, 'bond_models': {'embedding': BOND_EMBED_MODEL, 'reranker': BOND_RERANK_MODEL, 'requested_revisions': {'embedding': BOND_EMBED_REVISION, 'reranker': BOND_RERANK_REVISION}, 'resolved_commit_ids_if_loaded': BOND_MODEL_REVISIONS}, 'dependency_versions': dependency_versions()}
    (OUTPUT_DIRECTORY / 'stage1_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print('[DONE] Stage1: ' + json.dumps({'rows': len(metadata), 'pending': len(pending), 'bond_mode': selected_mode, 'technical': techsummary}, ensure_ascii=False), flush=True)
    return summary

#merge metadata and predictions
def assemble_inference(base_path, work_dir, verbose):
    curated = pandas.read_csv(base_path / 'database_metadata_curated.csv', sep='\t', dtype=str, on_bad_lines='skip').fillna('')
    curated.columns = curated.columns.str.strip()
    INFERENCE_DIR = base_path / 'METADATA_LLM_INFERENCE'
    if not INFERENCE_DIR.is_dir():
        raise FileNotFoundError(INFERENCE_DIR)
    fields = INPUT_COLUMNS
    no_entropy_fields = {'do_code', 'organ_uberon_code', 'bs_uberon_code'}
    INVALID_ENTRIES = {'unknown', 'missing', 'n/a', 'na', 'none', ''}
    entries = []
    #merge predictions for each run
    for unused_value, row in curated.iterrows():
        run = row['run_accession']
        entry = {}
        locked_fields = set()
        for metadata_field in fields:
            value = row.get(metadata_field, '').strip()
            if value and value.lower() not in INVALID_ENTRIES:
                entry[metadata_field] = value
                if metadata_field != 'run_accession' and metadata_field not in no_entropy_fields:
                    locked_fields.add(metadata_field)
            else:
                entry[metadata_field] = ''
        json_file = os.path.join(INFERENCE_DIR, f'{run}.json')
        inference_record = None
        if os.path.exists(json_file):
            try:
                if os.path.getsize(json_file) == 0:
                    raise ValueError('empty json file')
                with open(json_file, 'r', encoding='utf-8') as inference_file:
                    raw = inference_file.read().strip()
                    if not raw:
                        raise ValueError('empty json content')
                    inference_record = json.loads(raw)
            except Exception as read_error:
                if verbose:
                    print(f'[WARN] Bad JSON for run {run}: {json_file} ({read_error})')
                inference_record = None
        if isinstance(inference_record, dict) and run in inference_record:
            for inferred_field in inference_record[run]:
                if inferred_field in fields and inferred_field not in locked_fields:
                    field_value = inference_record[run][inferred_field]
                    if isinstance(field_value, list):
                        field_value = '; '.join(map(str, field_value))
                    field_value = field_value.strip() if isinstance(field_value, str) else str(field_value)
                    entry[inferred_field] = field_value if field_value else 'unknown'
        entries.append({field: entry.get(field) or 'unknown' for field in fields})
    path = work_dir / 'assembled_metadata.csv'
    pandas.DataFrame(entries, columns=fields).to_csv(path, index=False)
    return path
FINAL_COLUMNS = ['run_accession', 'study_accession', 'instrument_platform', 'library_selection', 'library_strategy', 'base_count', 'sequencing_source', 'biopsy_site', 'bs_uberon_code', 'biopsy_type', 'cell_line', 'cellosaurus_code', 'cell_type', 'cl_code', 'organ', 'organ_uberon_code', 'disease', 'do_code', 'is_cancer', 'treatment', 'treatment_time', 'response', 'age', 'sex', 'ethnicity']
CODE_FIELD = {'biopsy_site': 'bs_uberon_code', 'cell_line': 'cellosaurus_code', 'cell_type': 'cl_code', 'organ': 'organ_uberon_code', 'disease': 'do_code'}
MISSING_VALUES = {'', 'unknown', 'not applicable', 'no treatment', 'na', 'n/a', 'nan', 'none', 'null', 'missing', 'not provided', 'not available', 'unspecified'}
RESPONSE_ALLOWED = {'unknown', 'not applicable', 'no treatment', 'success', 'progressive', 'stable', 'control', 'resistant', 'responder', 'non-responder', 'relapse', 'sensitive'}
SEQUENCING_SOURCE_ALLOWED = {'bulk', 'single_cell_droplet_like', 'single_cell_plate_like', 'spatial', 'single_cell_unknown', 'unknown'}
IS_CANCER_ALLOWED = {'true', 'false', 'unknown'}
BLOCKERS: List[str] = []
WARNINGS: List[str] = []
COUNTS = defaultdict(int)

#trim surrounding whitespace
def text(input_value) -> str:
    if input_value is None:
        return ''
    return str(input_value).strip()

#prepare labels for comparison
def canon(input_value) -> str:
    input_value = unicodedata.normalize('NFKC', text(input_value))
    input_value = re.sub('\\s+', ' ', input_value)
    return input_value.casefold().strip()

#standardize a label column
def canon_series(label_series: pandas.Series) -> pandas.Series:
    return label_series.astype('string').fillna('').str.normalize('NFKC').str.strip().str.replace('\\s+', ' ', regex=True).str.casefold()

#identify missing values
def is_missing(annotation_value) -> bool:
    return canon(annotation_value) in MISSING_VALUES

#locate missing rows
def missing_mask(label_series: pandas.Series) -> pandas.Series:
    return canon_series(label_series).isin(MISSING_VALUES)

#split composite annotations
def split_multi(annotation_value: str) -> List[str]:
    annotation_value = text(annotation_value)
    if not annotation_value:
        return []
    return [input_value.strip() for input_value in annotation_value.split(';') if input_value.strip()]

#join distinct annotations
def join_multi(values: List[str]) -> str:
    results = []
    seen = set()
    for annotation_value in values:
        annotation_value = text(annotation_value)
        if not annotation_value:
            continue
        lookup_key = canon(annotation_value)
        if lookup_key not in seen:
            results.append(annotation_value)
            seen.add(lookup_key)
    return '; '.join(results) if results else 'unknown'

#mark cellosaurus provenance
def add_star(annotation_value: str) -> str:
    annotation_value = text(annotation_value)
    if not annotation_value:
        return annotation_value
    return annotation_value if annotation_value.endswith('*') else annotation_value + '*'

#standardize ontology code format
def normalize_ontology_code(annotation_value: str) -> str:
    annotation_value = text(annotation_value)
    if not annotation_value or is_missing(annotation_value):
        return 'unknown'
    if annotation_value.startswith('UBERON_'):
        annotation_value = 'UBERON:' + annotation_value[len('UBERON_'):]
    elif annotation_value.startswith('CL_'):
        annotation_value = 'CL:' + annotation_value[len('CL_'):]
    elif annotation_value.startswith('DOID_'):
        annotation_value = 'DOID:' + annotation_value[len('DOID_'):]
    return annotation_value

#read annotation table
def read_csv(path: Path) -> pandas.DataFrame:
    print(f'[READ] {category_from_filename(path) or path.name}')
    return pandas.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)

#find matching column name
def pick_col(metadata: pandas.DataFrame, aliases: List[str]) -> Optional[str]:
    lookup_table = {canon(available_column).replace(' ', '_'): available_column for available_column in metadata.columns}
    for column_alias in aliases:
        lookup_key = canon(column_alias).replace(' ', '_')
        if lookup_key in lookup_table:
            return lookup_table[lookup_key]
    return None
AUDIT_COLUMNS = ['run_accession', 'stage', 'source', 'source_file', 'review_id', 'column', 'old_value', 'new_value', 'old_code', 'new_code', 'action', 'reason', 'details']

class AuditWriter:

    #open audit file
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_file = gzip.open(path, 'wt', encoding='utf-8', newline='')
        self.writer = csv.DictWriter(self.audit_file, fieldnames=AUDIT_COLUMNS, extrasaction='ignore')
        self.writer.writeheader()

    #write audit entry
    def write(self, **row):
        final = {column_label: text(row.get(column_label, '')) for column_label in AUDIT_COLUMNS}
        self.writer.writerow(final)

    #close audit file
    def close(self):
        self.audit_file.close()

@dataclass
class OntologyTerm:
    code: str
    name: str
    synonyms: List[str] = field(default_factory=list)
    alt_ids: List[str] = field(default_factory=list)
    obsolete: bool = False
    replaced_by: List[str] = field(default_factory=list)

@dataclass
class Ontology:
    name: str
    version: str
    terms: Dict[str, OntologyTerm]
    allowed: Set[str]
    exact_index: Dict[str, Set[str]]
    alt_to_primary: Dict[str, str]

    #validate ontology code
    def valid_code(self, code: str) -> Optional[str]:
        code = normalize_ontology_code(code)
        if is_missing(code):
            return None
        if code in self.alt_to_primary:
            code = self.alt_to_primary[code]
        term = self.terms.get(code)
        if term and term.obsolete and term.replaced_by:
            for replacement_value in term.replaced_by:
                replacement_value = normalize_ontology_code(replacement_value)
                if replacement_value in self.allowed:
                    return replacement_value
        if code in self.allowed:
            return code
        return None

    #find exact ontology code
    def exact_code(self, value: str) -> Optional[str]:
        ids = self.exact_index.get(canon(value.rstrip('*').rstrip()), set())
        ids = {input_value for input_value in ids if input_value in self.allowed}
        if len(ids) == 1:
            return next(iter(ids))
        return None

    #find official ontology label
    def label(self, code: str) -> Optional[str]:
        code = self.valid_code(code)
        if not code:
            return None
        ontology_term = self.terms.get(code)
        return ontology_term.name if ontology_term else None

#read ontology terms
def parse_obo(path: Path, name: str) -> Ontology:
    terms: Dict[str, OntologyTerm] = {}
    version = ''
    current = None
    with open(path, 'rt', encoding='utf-8', errors='replace') as file_handle:
        for raw in file_handle:
            line = raw.rstrip('\n')
            if line.startswith('data-version:'):
                version = line.split(':', 1)[1].strip()
            if line == '[Term]':
                if current and current.get('id'):
                    _store_obo_term(current, terms)
                current = {'synonym': [], 'alt_id': [], 'replaced_by': []}
                continue
            if line.startswith('[') and line != '[Term]':
                if current and current.get('id'):
                    _store_obo_term(current, terms)
                current = None
                continue
            if current is None:
                continue
            if ': ' not in line:
                continue
            ontology_fields = line.split(': ', 1)
            key = ontology_fields[0]
            value = ontology_fields[1]
            if key in {'synonym', 'alt_id', 'replaced_by'}:
                current[key].append(value)
            else:
                current[key] = value
    if current and current.get('id'):
        _store_obo_term(current, terms)
    exact = defaultdict(set)
    alt_to_primary = {}
    allowed = {code for code, ontology_term in terms.items() if not ontology_term.obsolete}
    for code, ontology_term in terms.items():
        if ontology_term.name:
            exact[canon(ontology_term.name)].add(code)
        for reference_synonym in ontology_term.synonyms:
            exact[canon(reference_synonym)].add(code)
        for alternative in ontology_term.alt_ids:
            alt_to_primary[normalize_ontology_code(alternative)] = code
    return Ontology(name=name, version=version, terms=terms, allowed=allowed, exact_index=dict(exact), alt_to_primary=alt_to_primary)

#store ontology term
def _store_obo_term(raw: dict, terms: Dict[str, OntologyTerm]):
    code = normalize_ontology_code(raw['id'])
    name = text(raw.get('name', ''))
    synonyms = []
    for raw_synonym in raw.get('synonym', []):
        pattern_match = re.match('^"(.*?)"', raw_synonym)
        if pattern_match:
            synonyms.append(pattern_match.group(1))
    obsolete = canon(raw.get('is_obsolete', '')) == 'true'
    terms[code] = OntologyTerm(code=code, name=name, synonyms=synonyms, alt_ids=[normalize_ontology_code(alternative_code) for alternative_code in raw.get('alt_id', [])], obsolete=obsolete, replaced_by=[normalize_ontology_code(alternative_code) for alternative_code in raw.get('replaced_by', [])])

#build human anatomy reference
def build_human_uberon(human_path: Path, basic_path: Path) -> Ontology:
    human = parse_obo(human_path, 'UBERON-human')
    basic = parse_obo(basic_path, 'UBERON-basic')
    allowed = set(human.allowed)
    terms = {}
    for code in allowed:
        if code in basic.terms:
            terms[code] = basic.terms[code]
        elif code in human.terms:
            terms[code] = human.terms[code]
    exact = defaultdict(set)
    alt_to_primary = {}
    for code, ontology_term in terms.items():
        if ontology_term.name:
            exact[canon(ontology_term.name)].add(code)
        for reference_synonym in ontology_term.synonyms:
            exact[canon(reference_synonym)].add(code)
        for alternative in ontology_term.alt_ids:
            alt_to_primary[normalize_ontology_code(alternative)] = code
    return Ontology(name='UBERON-human', version=human.version, terms=terms, allowed=set(terms), exact_index=dict(exact), alt_to_primary=alt_to_primary)

@dataclass
class CellosaurusEntry:
    accession: str
    identifier: str
    synonyms: List[str]
    taxids: Set[str]
    sex: str
    age: str
    cell_types: List[Tuple[str, str]]
    sites: List[Tuple[str, str]]
    diseases: List[Tuple[str, str]]
    category: str

    @property
    #check for human origin
    def human(self) -> bool:
        return '9606' in self.taxids

    @property
    #require exclusively human origin
    def strict_human_for_propagation(self) -> bool:
        return self.taxids == {'9606'}

@dataclass
class CellosaurusDB:
    entries: Dict[str, CellosaurusEntry]
    alias_to_accessions: Dict[str, Set[str]]
    version: str

    #validate human cellosaurus accession
    def human_code(self, code: str) -> Optional[str]:
        code = text(code)
        if code.startswith('CVCL:'):
            code = code.replace('CVCL:', 'CVCL_', 1)
        cell_entry = self.entries.get(code)
        if cell_entry and cell_entry.strict_human_for_propagation:
            return code
        return None

    #identify human cell line
    def exact_human_alias(self, value: str) -> Optional[str]:
        lookup_key = canon(text(value).strip().rstrip('*').strip())
        if not lookup_key or lookup_key in MISSING_VALUES or lookup_key == 'primary tissue':
            return None
        ids = getattr(self, 'primary_name_index', {}).get(lookup_key, set())
        if len(ids) == 1:
            cell_accession = next(iter(ids))
            cell_entry = self.entries.get(cell_accession)
            if cell_entry and cell_entry.strict_human_for_propagation:
                return cell_accession
        if ids or low_information_cell_line_name(value):
            return None
        aliases = self.alias_to_accessions.get(lookup_key, set())
        if len(aliases) != 1:
            return None
        cell_accession = next(iter(aliases))
        cell_entry = self.entries.get(cell_accession)
        return cell_accession if cell_entry and cell_entry.strict_human_for_propagation else None

#read cellosaurus records
def parse_cellosaurus(path: Path) -> CellosaurusDB:
    entries = {}
    alias_index = defaultdict(set)
    version = ''
    source_record = defaultdict(list)

    #store cellosaurus record
    def flush():
        nonlocal source_record
        if not source_record.get('AC'):
            source_record = defaultdict(list)
            return
        cell_accession = text(source_record['AC'][0])
        if not cell_accession:
            source_record = defaultdict(list)
            return
        identifier = text(source_record['ID'][0]) if source_record.get('ID') else ''
        synonyms = []
        for line in source_record.get('SY', []):
            synonyms.extend([input_value.strip() for input_value in line.split(';') if input_value.strip()])
        taxids = set()
        for line in source_record.get('OX', []):
            taxids.update(re.findall('NCBI_TaxID=(\\d+)', line))
        sex = text(source_record['SX'][0]) if source_record.get('SX') else ''
        age = text(source_record['AG'][0]) if source_record.get('AG') else ''
        cell_types = []
        sites = []
        diseases = []
        category = text(source_record['CA'][0]) if source_record.get('CA') else ''
        for comment_line in source_record.get('CC', []):
            if comment_line.startswith('Cell type:'):
                pattern_match = re.search('CL=(CL[_:]\\d+)', comment_line)
                label = comment_line.split('Cell type:', 1)[1]
                label = label.split('; CL=', 1)[0].strip().rstrip('.')
                if pattern_match:
                    cell_types.append((label, normalize_ontology_code(pattern_match.group(1))))
            if comment_line.startswith('Derived from site:'):
                pattern_match = re.search('UBERON=(UBERON[_:]\\d+)', comment_line)
                if pattern_match:
                    parts = comment_line.split(';')
                    if len(parts) >= 2:
                        label = parts[-2].strip()
                    else:
                        label = ''
                    sites.append((label, normalize_ontology_code(pattern_match.group(1))))
        for disease_line in source_record.get('DI', []):
            doid_match = re.search('(DOID[:_]\\d+)', disease_line)
            if doid_match:
                code = normalize_ontology_code(doid_match.group(1))
                pieces = [input_value.strip().rstrip('.') for input_value in disease_line.split(';') if input_value.strip()]
                label = pieces[-1] if pieces else ''
                diseases.append((label, code))
        cell_entry = CellosaurusEntry(accession=cell_accession, identifier=identifier, synonyms=synonyms, taxids=taxids, sex=sex, age=age, cell_types=cell_types, sites=sites, diseases=diseases, category=category)
        entries[cell_accession] = cell_entry
        for alias in [identifier] + synonyms:
            if alias:
                alias_index[canon(alias)].add(cell_accession)
        source_record = defaultdict(list)
    with open(path, 'rt', encoding='utf-8', errors='replace') as file_handle:
        for raw in file_handle:
            line = raw.rstrip('\n')
            if line.startswith(' Version:'):
                version = line.split(':', 1)[1].strip()
            if line == '//':
                flush()
                continue
            if len(line) < 5:
                continue
            key = line[:2]
            value = line[5:].strip()
            if key in {'ID', 'AC', 'SY', 'OX', 'SX', 'AG', 'CC', 'DI', 'CA'}:
                source_record[key].append(value)
    flush()
    cell_line_database = CellosaurusDB(entries=entries, alias_to_accessions=dict(alias_index), version=version)
    preferred = defaultdict(set)
    for cell_accession, cell_entry in entries.items():
        if cell_entry.strict_human_for_propagation and cell_entry.identifier:
            preferred[canon(cell_entry.identifier)].add(cell_accession)
    cell_line_database.primary_name_index = dict(preferred)
    return cell_line_database

@dataclass
class ManualRule:
    original: str
    normalized: str
    code: str
    source_file: str
CATEGORY_MAP = {'CELL-LINE': 'cell_line', 'CELL_LINE': 'cell_line', 'CELLLINE': 'cell_line', 'CELL-TYPE': 'cell_type', 'CELL_TYPE': 'cell_type', 'CELLTYPE': 'cell_type', 'BIOPSY-SITE': 'biopsy_site', 'BIOPSY_SITE': 'biopsy_site', 'ORGAN': 'organ', 'DISEASE': 'disease', 'AGE': 'age', 'SEX': 'sex', 'ETNICITY': 'ethnicity', 'ETHNICITY': 'ethnicity', 'RESPONSE': 'response', 'TREATMENT': 'treatment', 'TREATMENT-TIME': 'treatment_time', 'TREATMENT_TIME': 'treatment_time', 'BIOPSY-TYPE': 'biopsy_type', 'BIOPSY_TYPE': 'biopsy_type', 'SEQUENCING-SOURCE': 'sequencing_source', 'SEQUENCING_SOURCE': 'sequencing_source', 'LIBRARY-SELECTION': 'library_selection', 'LIBRARY_SELECTION': 'library_selection', 'LIBRARY-STRATEGY': 'library_strategy', 'LIBRARY_STRATEGY': 'library_strategy', 'IS-CANCER': 'is_cancer', 'IS_CANCER': 'is_cancer'}

#identify dictionary field
def category_from_filename(path: Path) -> Optional[str]:
    name = path.name
    prefix = re.split(r'_(?:[0-9][^/]*_)?manual', name, flags=re.I)[0]
    prefix = prefix.upper().replace(' ', '_')
    for lookup_key, target in CATEGORY_MAP.items():
        if prefix == lookup_key:
            return target
    return None

#find semi-manual dictionaries
def find_manual_files() -> List[Path]:
    files = []
    for component in MANUAL_DIR.glob('*manual*.csv*'):
        if category_from_filename(component):
            files.append(component)
    return sorted(files)

#identify dictionary columns
def detect_manual_schema(data: pandas.DataFrame, field_name: str) -> Tuple[str, str, Optional[str]]:
    source = pick_col(data, ['value', 'original_value', 'source_value', 'raw_value', 'old_value', 'input_value'])
    if source is None:
        source = data.columns[0]
    target = pick_col(data, ['normalized_value', 'normalised_value', 'normalization', 'normalisation', 'new_value', 'decision_value', 'final_value', 'normalized', 'normalised', f'normalized_{field_name}', f'{field_name}_normalized', f'{field_name}_normalised', 'name', 'replacement'])
    code_aliases = ['normalized_code', 'ontology_code', 'new_code', 'decision_code', 'code']
    specific = CODE_FIELD.get(field_name)
    if specific:
        code_aliases.insert(0, specific)
    code_col = pick_col(data, code_aliases)
    if target is None:
        ignore = {source, code_col}
        possibilities = []
        for column_label in data.columns:
            normalized_column_name = canon(column_label)
            if column_label in ignore:
                continue
            if any((token in normalized_column_name for token in ['cosine', 'score', 'prob', 'comment', 'evidence', 'source', 'review', 'similarity'])):
                continue
            possibilities.append(column_label)
        if not possibilities:
            raise ValueError(f'Cannot detect normalized-value column for {field_name}: {list(data.columns)}')
        target = possibilities[0]
    return (source, target, code_col)

#load semi-manual rules
def load_manual_rules() -> Dict[str, Dict[str, ManualRule]]:
    rules: Dict[str, Dict[str, ManualRule]] = defaultdict(dict)
    files = find_manual_files()
    if not files:
        raise FileNotFoundError(f'No *manual*.csv* files in {MANUAL_DIR}')
    print(f'[MANUAL] {len(files)} dictionary files')
    #read each field dictionary
    for path in files:
        field_name = category_from_filename(path)
        if field_name is None:
            continue
        data = read_csv(path)
        dictionary_columns = detect_manual_schema(data, field_name)
        source_field = dictionary_columns[0]
        target_field = dictionary_columns[1]
        code_col = dictionary_columns[2]
        #index rules by original annotation
        for row in data.itertuples(index=False):
            dictionary_record = row._asdict()
            original = text(dictionary_record[source_field])
            normalized = text(dictionary_record[target_field])
            if not original or not normalized:
                continue
            code = text(dictionary_record[code_col]) if code_col else ''
            lookup_key = canon(original)
            rule = ManualRule(original=original, normalized=normalized, code=code, source_file=path.name)
            old = rules[field_name].get(lookup_key)
            if old:
                same_value = canon(old.normalized) == canon(normalized)
                same_code = normalize_ontology_code(old.code) == normalize_ontology_code(code)
                if not (same_value and same_code):
                    if is_missing(old.normalized) and (not is_missing(normalized)):
                        rules[field_name][lookup_key] = rule
                        continue
                    if not is_missing(old.normalized) and is_missing(normalized):
                        continue
                    BLOCKERS.append(f'Conflicting informative manual dictionary rules: {field_name} / {original!r} -> {old.normalized!r} versus {normalized!r}')
                    continue
            rules[field_name][lookup_key] = rule
    return dict(rules)

#apply semi-manual dictionaries
def apply_manual_rules(metadata: pandas.DataFrame, rules, audit: AuditWriter):
    #apply each dictionary to its field
    for field_name, mapping in rules.items():
        if field_name not in metadata.columns:
            WARNINGS.append(f'Manual dictionary target column absent: {field_name}')
            continue
        print(f'[MANUAL] {field_name}: {len(mapping):,} dictionary entries')
        old_values = metadata[field_name].copy()
        keys = canon_series(metadata[field_name])
        marked = old_values.str.contains('\\*(?=\\s*(?:;|$))', regex=True) if field_name in MARKED_FIELDS else pandas.Series(False, index=metadata.index)
        if marked.any():
            keys.loc[marked] = canon_series(old_values.loc[marked].str.replace('\\s*\\*(?=\\s*(?:;|$))', '', regex=True))
        value_map = {lookup_key: annotation_value.normalized for lookup_key, annotation_value in mapping.items()}
        new_values = keys.map(value_map)
        marked_matches = marked & new_values.notna()
        replacements = {}
        #restore stars on matching components
        for old, new in zip(old_values.loc[marked_matches], new_values.loc[marked_matches]):
            if old in replacements:
                continue
            old_parts = split_multi(old)
            new_parts = split_multi(new)
            if len(new_parts) == len(old_parts):
                new = '; '.join((add_star(label) if source.endswith('*') else label for source, label in zip(old_parts, new_parts)))
            elif all((part.endswith('*') for part in old_parts)):
                new = '; '.join((add_star(label) for label in new_parts))
            else:
                raise ValueError(f'Ambiguous Cellosaurus provenance in {field_name}: {old!r} -> {new!r}')
            replacements[old] = new
        new_values.loc[marked_matches] = old_values.loc[marked_matches].map(replacements)
        mask_value = new_values.notna() & (new_values.astype(str) != metadata[field_name].astype(str))
        code_field = CODE_FIELD.get(field_name)
        if code_field and code_field in metadata.columns:
            old_codes = metadata[code_field].copy()
            code_map = {lookup_key: normalize_ontology_code(annotation_value.code) for lookup_key, annotation_value in mapping.items() if text(annotation_value.code)}
            new_codes = keys.map(code_map)
            mask_code = new_codes.notna() & (new_codes.astype(str) != metadata[code_field].astype(str))
        else:
            old_codes = None
            new_codes = None
            mask_code = pandas.Series(False, index=metadata.index)
        changed = mask_value | mask_code
        metadata.loc[mask_value, field_name] = new_values[mask_value]
        if code_field and new_codes is not None:
            metadata.loc[mask_code, code_field] = new_codes[mask_code]
        for row_index in metadata.index[changed]:
            rule = mapping.get(keys.at[row_index])
            audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='manual_dictionary', source='manual', source_file=rule.source_file if rule else '', column=field_name, old_value=old_values.at[row_index], new_value=metadata.at[row_index, field_name], old_code=old_codes.at[row_index] if old_codes is not None else '', new_code=metadata.at[row_index, code_field] if code_field else '', action='NORMALIZE', reason='exact semi-manual dictionary mapping')
        COUNTS[f'manual_{field_name}'] += int(changed.sum())

#locate field reassignment rules
def find_inference_mix() -> Optional[Path]:
    found = sorted(MANUAL_DIR.glob('inference_mix_column*.csv*'))
    if not found:
        WARNINGS.append(f'No inference_mix_column file found in {MANUAL_DIR}')
        return None
    if len(found) > 1:
        WARNINGS.append(f'Several inference_mix_column files found; using {found[-1].name}')
    return found[-1]

#move annotations between fields
def apply_inference_mix(metadata: pandas.DataFrame, audit: AuditWriter, conflicts: AuditWriter):
    path = find_inference_mix()
    if path is None:
        return
    data = read_csv(path)
    value_col = pick_col(data, ['value', 'original_value', 'source_value'])
    target_col = pick_col(data, ['column_rearrange', 'target_column', 'decision_target_column', 'column_target'])
    source_col = pick_col(data, ['source_column', 'original_column'])
    normalized_col = pick_col(data, ['normalized_value', 'decision_value', 'new_value', 'final_value'])
    if not value_col or not target_col:
        raise ValueError('inference_mix_column must contain value + column_rearrange/target_column')
    rules = {}
    for unused_value, row in data.iterrows():
        value = text(row[value_col])
        target = text(row[target_col])
        if not value or not target:
            continue
        if target not in metadata.columns:
            continue
        source_field = text(row[source_col]) if source_col else ''
        normalized = text(row[normalized_col]) if normalized_col else value
        if not normalized:
            normalized = value
        lookup_key = (source_field, canon(value))
        if lookup_key in rules:
            old_target = rules[lookup_key][0]
            if old_target != target:
                BLOCKERS.append(f'Conflicting inference_mix target for {value!r}: {old_target} / {target}')
                continue
        rules[lookup_key] = (target, normalized)
    candidate_source_columns = [field_name_value for field_name_value in FINAL_COLUMNS if field_name_value not in {'run_accession', 'study_accession'}]
    explicit = defaultdict(dict)
    generic = {}
    for (source_field, key), (target, normalized) in rules.items():
        if source_field:
            explicit[source_field][key] = (target, normalized)
        else:
            generic[key] = (target, normalized)
    for source_field, src_rules in explicit.items():
        if source_field not in metadata.columns:
            continue
        keys = canon_series(metadata[source_field])
        for target in sorted({input_value[0] for input_value in src_rules.values()}):
            k_to_norm = {lookup_key: norm for lookup_key, (destination_field, norm) in src_rules.items() if destination_field == target}
            matching = keys.isin(k_to_norm)
            if target == source_field:
                continue
            can_fill = matching & missing_mask(metadata[target])
            occupied = matching & ~missing_mask(metadata[target])
            new_values = keys.map(k_to_norm)
            for row_index in metadata.index[can_fill]:
                old_source = metadata.at[row_index, source_field]
                old_target = metadata.at[row_index, target]
                metadata.at[row_index, target] = new_values.at[row_index]
                metadata.at[row_index, source_field] = 'unknown'
                if source_field in CODE_FIELD:
                    metadata.at[row_index, CODE_FIELD[source_field]] = 'unknown'
                audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='column_reassignment', source='inference_mix_column', source_file=path.name, column=f'{source_field}->{target}', old_value=f'{old_source} | {old_target}', new_value=f'unknown | {metadata.at[row_index, target]}', action='REASSIGN_COLUMN', reason='target column was missing')
            for row_index in metadata.index[occupied]:
                conflicts.write(run_accession=metadata.at[row_index, 'run_accession'], stage='column_reassignment', source='inference_mix_column', source_file=path.name, column=f'{source_field}->{target}', old_value=metadata.at[row_index, source_field], new_value=metadata.at[row_index, target], action='PRESERVE_BOTH', reason='target already informative; no overwrite')
            COUNTS['column_reassignments'] += int(can_fill.sum())
            COUNTS['column_reassignments_blocked'] += int(occupied.sum())
    if generic:
        for source_field in candidate_source_columns:
            keys = canon_series(metadata[source_field])
            suggested_target = keys.map({lookup_key: target for lookup_key, (target, unused_value) in generic.items()})
            suggested_value = keys.map({lookup_key: norm for lookup_key, (unused_value, norm) in generic.items()})
            for target in sorted({input_value[0] for input_value in generic.values() if input_value[0] in metadata.columns}):
                if target == source_field:
                    continue
                matching = suggested_target.eq(target)
                can_fill = matching & missing_mask(metadata[target])
                occupied = matching & ~missing_mask(metadata[target])
                for row_index in metadata.index[can_fill]:
                    old_source = metadata.at[row_index, source_field]
                    old_target = metadata.at[row_index, target]
                    metadata.at[row_index, target] = suggested_value.at[row_index]
                    metadata.at[row_index, source_field] = 'unknown'
                    if source_field in CODE_FIELD:
                        metadata.at[row_index, CODE_FIELD[source_field]] = 'unknown'
                    audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='column_reassignment', source='inference_mix_column', source_file=path.name, column=f'{source_field}->{target}', old_value=f'{old_source} | {old_target}', new_value=f'unknown | {metadata.at[row_index, target]}', action='REASSIGN_COLUMN', reason='target column was missing')
                for row_index in metadata.index[occupied]:
                    conflicts.write(run_accession=metadata.at[row_index, 'run_accession'], stage='column_reassignment', source='inference_mix_column', source_file=path.name, column=f'{source_field}->{target}', old_value=metadata.at[row_index, source_field], new_value=metadata.at[row_index, target], action='PRESERVE_BOTH', reason='target already informative; no overwrite')
                COUNTS['column_reassignments'] += int(can_fill.sum())

#repair ontology codes
def repair_ontology_column(metadata: pandas.DataFrame, value_col: str, code_col: str, ontology: Ontology, audit: AuditWriter):
    print(f'[ONTOLOGY] {value_col} / {code_col} using {ontology.name}')
    annotation_pairs = metadata[[value_col, code_col]].drop_duplicates().copy()
    transform = {}
    for row in annotation_pairs.itertuples(index=False):
        value = getattr(row, value_col)
        code = getattr(row, code_col)
        key = value + '\x1e' + code
        transform[key] = repair_one_pair(value, code, ontology)
    pair_keys = metadata[value_col].astype(str) + '\x1e' + metadata[code_col].astype(str)
    new_codes = pair_keys.map(transform)
    changed = new_codes != metadata[code_col]
    old_codes = metadata[code_col].copy()
    metadata.loc[changed, code_col] = new_codes[changed]
    for row_index in metadata.index[changed]:
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='ontology_repair', source=ontology.name, column=value_col, old_value=metadata.at[row_index, value_col], new_value=metadata.at[row_index, value_col], old_code=old_codes.at[row_index], new_code=metadata.at[row_index, code_col], action='CODE_REPAIR', reason='text preserved; ontology code validated/recovered by exact label or synonym only')
    COUNTS[f'ontology_repair_{value_col}'] += int(changed.sum())

#repair cellosaurus codes
def repair_cellosaurus_codes(metadata: pandas.DataFrame, cell_line_database: CellosaurusDB, audit: AuditWriter):
    annotation_pairs = metadata[['cell_line', 'cellosaurus_code']].drop_duplicates()
    transform = {}
    for row in annotation_pairs.itertuples(index=False):
        key = row.cell_line + '\x1e' + row.cellosaurus_code
        transform[key] = repair_cellosaurus_pair(row.cell_line, row.cellosaurus_code, cell_line_database)
    pair_keys = metadata['cell_line'].astype(str) + '\x1e' + metadata['cellosaurus_code'].astype(str)
    new_codes = pair_keys.map(transform)
    changed = new_codes != metadata['cellosaurus_code']
    old_codes = metadata['cellosaurus_code'].copy()
    metadata.loc[changed, 'cellosaurus_code'] = new_codes[changed]
    for row_index in metadata.index[changed]:
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='cellosaurus_matching', source='Cellosaurus', column='cell_line', old_value=metadata.at[row_index, 'cell_line'], new_value=metadata.at[row_index, 'cell_line'], old_code=old_codes.at[row_index], new_code=metadata.at[row_index, 'cellosaurus_code'], action='CVCL_REPAIR', reason='exact unique Cellosaurus identifier/synonym; human entry only')
    COUNTS['cellosaurus_code_repairs'] += int(changed.sum())
AGE_STAGE_MAP = {'embryo': 'embryonic', 'embryonic': 'embryonic', 'embryonal': 'embryonic', 'fetus': 'fetal', 'foetus': 'fetal', 'fetal': 'fetal', 'foetal': 'fetal', 'blastocyst': 'blastocyst', 'blastocyst stage': 'blastocyst', 'newborn': 'neonatal', 'neonate': 'neonatal', 'neonatal': 'neonatal'}

#standardize one age component
def normalize_age_component(annotation_value: str) -> str:
    annotation_value = text(annotation_value)
    if not annotation_value:
        return 'unknown'
    starred = annotation_value.endswith('*')
    base = annotation_value[:-1].strip() if starred else annotation_value
    lower = canon(base)
    if lower in AGE_STAGE_MAP:
        results = AGE_STAGE_MAP[lower]
        return add_star(results) if starred else results
    if lower in MISSING_VALUES:
        return add_star('unknown') if starred else 'unknown'
    if re.fullmatch('\\d+(?:\\.\\d+)?', base.strip()):
        return annotation_value
    compact = re.sub('\\s+', '', base.upper())
    if re.fullmatch('(?:\\d+Y)?(?:\\d+MO)?(?:\\d+D)?', compact) and compact:
        return add_star(compact) if starred else compact
    age_expression = lower
    age_expression = re.sub('^\\s*age\\s*[:=]\\s*', '', age_expression)
    pattern = re.compile('(\\d+)\\s*(years?|yrs?|yr|y|ans?|ann(?:ée|ees?|ées?)|months?|mos?|mo|mois|weeks?|wks?|wk|w|days?|d|jours?)\\b', flags=re.I)
    matches = list(pattern.finditer(age_expression))
    if not matches:
        return annotation_value
    residual = pattern.sub(' ', age_expression)
    residual = re.sub('[\\s,;:+/_-]+', ' ', residual).strip()
    residual = re.sub('\\b(and|et|old|of age|aged)\\b', ' ', residual)
    residual = re.sub('\\s+', ' ', residual).strip()
    if residual:
        return annotation_value
    years = []
    months = []
    days = []
    for pattern_match in matches:
        age_amount = int(pattern_match.group(1))
        unit = canon(pattern_match.group(2))
        if unit in {'year', 'years', 'yr', 'yrs', 'y', 'an', 'ans', 'année', 'années', 'annee', 'annees'}:
            years.append(age_amount)
        elif unit in {'month', 'months', 'mo', 'mos', 'mois'}:
            months.append(age_amount)
        elif unit in {'week', 'weeks', 'wk', 'wks', 'w'}:
            days.append(age_amount * 7)
        elif unit in {'day', 'days', 'd', 'jour', 'jours'}:
            days.append(age_amount)
    parts = []
    if years:
        parts.append(f'{sum(years)}Y')
    if months:
        parts.append(f'{sum(months)}MO')
    if days:
        parts.append(f'{sum(days)}D')
    if not parts:
        return annotation_value
    results = ''.join(parts)
    return add_star(results) if starred else results

#standardize composite ages
def normalize_age_value(annotation_value: str) -> str:
    annotation_components = split_multi(annotation_value)
    if len(annotation_components) <= 1:
        return normalize_age_component(annotation_value)
    return join_multi([normalize_age_component(input_value) for input_value in annotation_components])
SEX_MAP = {'m': 'male', 'male': 'male', 'man': 'male', 'boy': 'male', 'masculine': 'male', 'f': 'female', 'female': 'female', 'woman': 'female', 'girl': 'female', 'feminine': 'female', 'unknown': 'unknown', 'unk': 'unknown', 'not known': 'unknown', 'not reported': 'unknown', 'human': 'unknown'}

#standardize one sex label
def normalize_sex_component(annotation_value: str) -> str:
    annotation_value = text(annotation_value)
    starred = annotation_value.endswith('*')
    base = annotation_value[:-1].strip() if starred else annotation_value
    canonical_label = canon(base)
    results = SEX_MAP.get(canonical_label)
    if results is None:
        results = 'unknown'
    return add_star(results) if starred else results

#standardize reported sex
def normalize_sex(annotation_value: str) -> str:
    canonical_label = canon(annotation_value)
    if canonical_label in {'both', 'mixed', 'male and female', 'female and male', 'male/female', 'female/male'}:
        return 'female; male'
    annotation_components = split_multi(annotation_value)
    if not annotation_components:
        return 'unknown'
    results = [normalize_sex_component(input_value) for input_value in annotation_components]
    return join_multi(sorted(results, key=canon))

#standardize reported ethnicity
def normalize_ethnicity(annotation_value: str) -> str:
    annotation_components = split_multi(annotation_value)
    if not annotation_components:
        return 'unknown'
    results = []
    for comp in annotation_components:
        canonical_label = canon(comp)
        if canonical_label in {'human', 'homo sapiens', 'not reported', 'not known', 'n/a', 'na', 'unknown'}:
            results.append('unknown')
        else:
            results.append(canonical_label)
    return join_multi(results)
GENERIC_RESPONSE_MAP = {'unknown': 'unknown', 'not applicable': 'not applicable', 'n/a': 'not applicable', 'na': 'not applicable', 'no treatment': 'no treatment', 'untreated': 'no treatment', 'success': 'success', 'progressive': 'progressive', 'progression': 'progressive', 'progressive disease': 'progressive', 'stable': 'stable', 'stable disease': 'stable', 'nonpr': 'stable', 'control': 'control', 'resistant': 'resistant', 'resistance': 'resistant', 'responder': 'responder', 'response': 'responder', 'yes': 'responder', 'y': 'responder', 'non-responder': 'non-responder', 'non responder': 'non-responder', 'nonresponder': 'non-responder', 'no': 'non-responder', 'n': 'non-responder', 'relapse': 'relapse', 'relapsed': 'relapse', 'sensitive': 'sensitive'}

#standardize treatment response
def normalize_response(annotation_value: str) -> str:
    annotation_components = split_multi(annotation_value)
    if not annotation_components:
        return 'unknown'
    results = []
    for comp in annotation_components:
        canonical_label = canon(comp)
        mapped = GENERIC_RESPONSE_MAP.get(canonical_label)
        if mapped is None:
            mapped = 'unknown'
        results.append(mapped)
    return join_multi(results)

#standardize cancer status
def normalize_is_cancer(annotation_value: str) -> str:
    canonical_label = canon(annotation_value)
    if canonical_label in {'true', '1', 'yes', 'y', 'cancer', 'tumor', 'tumour', 'malignant'}:
        return 'true'
    if canonical_label in {'false', '0', 'no', 'n', 'healthy', 'normal', 'non-cancer', 'non cancer'}:
        return 'false'
    return 'unknown'

#normalize a derived annotation
def manual_normalize_derived(field_name: str, value: str, code: str, manual_rules) -> Tuple[str, str]:
    rules = manual_rules.get(field_name, {})
    rule = rules.get(canon(value))
    if rule:
        value = rule.normalized
        if rule.code:
            code = normalize_ontology_code(rule.code)
    return (value, code)

#prepare cell line annotations
def cellosaurus_plan(code_string: str, cell_line_database: CellosaurusDB, cell_ontology: Ontology, uberon: Ontology, doid: Ontology, manual_rules):
    codes = split_multi(code_string)
    if not codes:
        return {}
    entries = []
    for annotation_code in codes:
        cell_entry = cell_line_database.entries.get(annotation_code)
        if not cell_entry:
            return {}
        if not cell_entry.strict_human_for_propagation:
            return {}
        entries.append(cell_entry)
    plan = {}
    cell_types = []
    for cell_entry in entries:
        for label, code in cell_entry.cell_types:
            valid = cell_ontology.valid_code(code)
            if valid:
                official = cell_ontology.label(valid) or label
                derived_cell_type = manual_normalize_derived('cell_type', official, valid, manual_rules)
                official = derived_cell_type[0]
                valid = derived_cell_type[1]
                cell_types.append((official, valid))
    if cell_types:
        unique_values = {}
        for label, code in cell_types:
            unique_values[canon(label), code] = (label, code)
        annotation_values = [input_value[0] for input_value in unique_values.values()]
        codes_out = [input_value[1] for input_value in unique_values.values()]
        plan['cell_type'] = (join_multi([add_star(input_value) for input_value in annotation_values]), join_multi(codes_out))
    sexes = []
    for cell_entry in entries:
        if cell_entry.sex:
            normalized_trait = normalize_sex(cell_entry.sex)
            if all((canon(input_value.rstrip('*')) in {'male', 'female', 'unknown'} for input_value in split_multi(normalized_trait))):
                sexes.extend(split_multi(normalized_trait))
    sexes = [input_value for input_value in sexes if canon(input_value) in {'male', 'female'}]
    if sexes:
        plan['sex'] = (join_multi([add_star(input_value) for input_value in sorted(set(sexes), key=canon)]), '')
    ages = []
    for cell_entry in entries:
        if not cell_entry.age:
            continue
        if canon(cell_entry.age) in {'age unspecified', 'unspecified', 'unknown'}:
            continue
        normalized_trait = normalize_age_value(cell_entry.age)
        if re.fullmatch('(?:\\d+Y)?(?:\\d+MO)?(?:\\d+D)?', normalized_trait) and normalized_trait:
            ages.append(normalized_trait)
        elif canon(normalized_trait) in AGE_STAGE_MAP.values():
            ages.append(normalized_trait)
    if ages:
        plan['age'] = (join_multi([add_star(input_value) for input_value in sorted(set(ages), key=canon)]), '')
    diseases = []
    for cell_entry in entries:
        for label, code in cell_entry.diseases:
            valid = doid.valid_code(code)
            if not valid and label:
                valid = doid.exact_code(label)
            if not valid:
                continue
            official = doid.label(valid) or label
            derived_disease = manual_normalize_derived('disease', official, valid, manual_rules)
            official = derived_disease[0]
            valid = derived_disease[1]
            valid = doid.valid_code(valid)
            if valid:
                diseases.append((official, valid))
    if diseases:
        unique_values = {}
        for label, code in diseases:
            unique_values[canon(label), code] = (label, code)
        plan['disease'] = (join_multi([add_star(input_value[0]) for input_value in unique_values.values()]), join_multi([input_value[1] for input_value in unique_values.values()]))
    sites = []
    for cell_entry in entries:
        for label, code in cell_entry.sites:
            valid = uberon.valid_code(code)
            if not valid:
                continue
            official = uberon.label(valid) or label
            derived_site = manual_normalize_derived('biopsy_site', official, valid, manual_rules)
            official = derived_site[0]
            valid = derived_site[1]
            valid = uberon.valid_code(valid)
            if valid:
                sites.append((official, valid))
    if sites:
        unique_values = {}
        for label, code in sites:
            unique_values[canon(label), code] = (label, code)
        plan['biopsy_site'] = (join_multi([add_star(input_value[0]) for input_value in unique_values.values()]), join_multi([input_value[1] for input_value in unique_values.values()]))
    return plan

#fill fields from cellosaurus
def propagate_cellosaurus(metadata: pandas.DataFrame, cell_line_database: CellosaurusDB, cell_ontology: Ontology, uberon: Ontology, doid: Ontology, manual_rules, audit: AuditWriter):
    print('[CELLOSAURUS] Propagation')
    unique_codes = [input_value for input_value in metadata['cellosaurus_code'].drop_duplicates() if not is_missing(input_value)]
    plans = {}
    #look up each distinct accession once
    for code_string in unique_codes:
        plans[code_string] = cellosaurus_plan(code_string, cell_line_database, cell_ontology, uberon, doid, manual_rules)
    for code_string, plan in plans.items():
        if not plan:
            continue
        base_mask = metadata['cellosaurus_code'].eq(code_string)
        #fill fields supported by cellosaurus
        for field_name, (propagated_value, propagated_code) in plan.items():
            target_mask = base_mask & missing_mask(metadata[field_name])
            if not target_mask.any():
                continue
            code_field = CODE_FIELD.get(field_name)
            old_values = metadata.loc[target_mask, field_name].copy()
            if code_field:
                old_codes = metadata.loc[target_mask, code_field].copy()
            else:
                old_codes = None
            metadata.loc[target_mask, field_name] = propagated_value
            if code_field and propagated_code:
                metadata.loc[target_mask, code_field] = propagated_code
            for row_index in metadata.index[target_mask]:
                audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='cellosaurus_propagation', source='Cellosaurus', column=field_name, old_value=old_values.at[row_index], new_value=metadata.at[row_index, field_name], old_code=old_codes.at[row_index] if old_codes is not None else '', new_code=metadata.at[row_index, code_field] if code_field else '', action='INFER_IF_MISSING', reason='verified strict-human Cellosaurus entry; target was missing', details=f'cellosaurus_code={code_string}')
            COUNTS[f'cellosaurus_propagated_{field_name}'] += int(target_mask.sum())

#transform distinct column values
def normalize_column_with_function(metadata: pandas.DataFrame, column_name: str, normalize_value_function, audit: AuditWriter, reason: str):
    old = metadata[column_name].copy()
    new = old.map(normalize_value_function)
    changed = new.astype(str) != old.astype(str)
    metadata.loc[changed, column_name] = new[changed]
    for row_index in metadata.index[changed]:
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='closed_vocabulary', source='deterministic', column=column_name, old_value=old.at[row_index], new_value=metadata.at[row_index, column_name], action='NORMALIZE', reason=reason)
    COUNTS[f'closed_{column_name}'] += int(changed.sum())

#standardize controlled vocabularies
def normalize_closed_vocabularies(metadata: pandas.DataFrame, audit: AuditWriter):
    normalize_column_with_function(metadata, 'age', normalize_age_value, audit, 'explicit age units normalized to Y/MO/D; unitless numbers preserved')
    normalize_column_with_function(metadata, 'sex', normalize_sex, audit, 'controlled sex vocabulary')
    normalize_column_with_function(metadata, 'ethnicity', normalize_ethnicity, audit, 'lowercase ethnicity vocabulary')
    normalize_column_with_function(metadata, 'response', normalize_response, audit, '12-category response vocabulary')
    normalize_column_with_function(metadata, 'is_cancer', normalize_is_cancer, audit, 'is_cancer describes malignant status of sequenced material')
    bad_strategy = metadata['library_strategy'].ne('RNA-Seq')
    for row_index in metadata.index[bad_strategy]:
        old = metadata.at[row_index, 'library_strategy']
        metadata.at[row_index, 'library_strategy'] = 'RNA-Seq'
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='closed_vocabulary', source='corpus_definition', column='library_strategy', old_value=old, new_value='RNA-Seq', action='NORMALIZE', reason='all Stage2 records belong to the human Illumina RNA-seq corpus')
    treatment_missing = missing_mask(metadata['treatment'])
    time_missing = missing_mask(metadata['treatment_time'])
    response_missing = missing_mask(metadata['response'])
    fill_time = treatment_missing & time_missing
    fill_response = treatment_missing & response_missing
    metadata.loc[fill_time, 'treatment_time'] = 'not applicable'
    metadata.loc[fill_response, 'response'] = 'not applicable'
BLOOD_SITE_TERMS = {'blood', 'peripheral blood', 'whole blood', 'blood plasma', 'plasma', 'serum', 'pbmc', 'peripheral blood mononuclear cell', 'peripheral blood mononuclear cells'}
BLOOD_UBERON_CODES = {'UBERON:0000178', 'UBERON:0001969'}

#find invalid ontology codes
def invalid_ontology_codes(series: pandas.Series, ontology: Ontology) -> int:
    invalid = 0
    for annotation_value in series.drop_duplicates():
        for code in split_multi(annotation_value):
            if is_missing(code):
                continue
            if ontology.valid_code(code) is None:
                invalid += 1
    return invalid

#find invalid cellosaurus codes
def invalid_cellosaurus_codes(series: pandas.Series, cell_line_database: CellosaurusDB) -> int:
    invalid = 0
    for annotation_value in series.drop_duplicates():
        for code in split_multi(annotation_value):
            if is_missing(code):
                continue
            if cell_line_database.human_code(code) is None:
                invalid += 1
    return invalid

#count codes containing stars
def count_stars_in_codes(metadata: pandas.DataFrame) -> int:
    code_cols = ['bs_uberon_code', 'cellosaurus_code', 'cl_code', 'organ_uberon_code', 'do_code']
    total = 0
    for column_label in code_cols:
        total += int(metadata[column_label].astype(str).str.contains('\\*', regex=True).sum())
    return total

#validate reported sex
def validate_sex(metadata: pandas.DataFrame) -> int:
    invalid = 0
    for annotation_value in metadata['sex'].drop_duplicates():
        for input_value in split_multi(annotation_value):
            base = input_value[:-1] if input_value.endswith('*') else input_value
            if canon(base) not in {'male', 'female', 'unknown'}:
                invalid += 1
    return invalid

#validate treatment responses
def validate_response(metadata: pandas.DataFrame) -> int:
    invalid = 0
    for annotation_value in metadata['response'].drop_duplicates():
        for input_value in split_multi(annotation_value):
            if canon(input_value) not in RESPONSE_ALLOWED:
                invalid += 1
    return invalid

#validate cancer status
def validate_is_cancer(metadata: pandas.DataFrame) -> int:
    return int((~canon_series(metadata['is_cancer']).isin(IS_CANCER_ALLOWED)).sum())

#validate sequencing sources
def validate_sequencing_source(metadata: pandas.DataFrame) -> int:
    return int((~canon_series(metadata['sequencing_source']).isin(SEQUENCING_SOURCE_ALLOWED)).sum())

#check publication criteria
def publication_validation(metadata: pandas.DataFrame, input_rows: int, uberon: Ontology, doid: Ontology, cell_ontology: Ontology, cellosaurus: CellosaurusDB):
    result = {}
    result['input_runs'] = input_rows
    result['output_runs'] = len(metadata)
    result['lost_or_added_runs'] = abs(len(metadata) - input_rows)
    result['duplicated_run_accessions'] = int(metadata['run_accession'].duplicated().sum())
    result['invalid_uberon_biopsy_codes'] = invalid_ontology_codes(metadata['bs_uberon_code'], uberon)
    result['invalid_uberon_organ_codes'] = invalid_ontology_codes(metadata['organ_uberon_code'], uberon)
    result['invalid_doid_codes'] = invalid_ontology_codes(metadata['do_code'], doid)
    result['invalid_cl_codes'] = invalid_ontology_codes(metadata['cl_code'], cell_ontology)
    result['invalid_or_nonhuman_cvcl_codes'] = invalid_cellosaurus_codes(metadata['cellosaurus_code'], cellosaurus)
    result['stars_in_ontology_codes'] = count_stars_in_codes(metadata)
    result['invalid_response_values'] = validate_response(metadata)
    result['invalid_sex_values'] = validate_sex(metadata)
    result['invalid_is_cancer_values'] = validate_is_cancer(metadata)
    result['invalid_sequencing_source_values'] = validate_sequencing_source(metadata)
    result['non_RNA_Seq_library_strategy'] = int(metadata['library_strategy'].ne('RNA-Seq').sum())
    result.update(additional_publication_checks(metadata, cellosaurus))
    technical_errors = [lookup_key for lookup_key, annotation_value in result.items() if lookup_key not in {'input_runs', 'output_runs'} and isinstance(annotation_value, int) and (annotation_value != 0)]
    if BLOCKERS:
        technical_errors.append('internal_blockers')
    result['blockers'] = BLOCKERS
    result['warnings'] = WARNINGS
    result['publication_gate'] = 'PASS' if not technical_errors else 'FAIL'
    return result

#export column statistics
def write_column_statistics(metadata: pandas.DataFrame, path: Path):
    rows = []
    for column_label in metadata.columns:
        rows.append({'column': column_label, 'rows': len(metadata), 'distinct_values': int(metadata[column_label].nunique(dropna=False)), 'unknown_or_missing': int(missing_mask(metadata[column_label]).sum()), 'starred_values': int(metadata[column_label].astype(str).str.contains('\\*', regex=True).sum())})
    pandas.DataFrame(rows).to_csv(path, index=False)

#export distinct value counts
def write_unique_summary(metadata: pandas.DataFrame, path: Path):
    first = True
    for column_label in metadata.columns:
        counts = metadata[column_label].value_counts(dropna=False).rename_axis('value').reset_index(name='count')
        counts.insert(0, 'column', column_label)
        counts.to_csv(path, index=False, mode='w' if first else 'a', header=first, compression='gzip')
        first = False
ONTOLOGY_ROOTS = {'CL:0000000', 'DOID:4', 'UBERON:0001062'}
KNOWN_NONHUMAN_ANATOMY = {'UBERON:2100623'}
ACTIVE_HUMAN_UBERON = None
BASIC_UBERON_EXACT = {}
HUMAN_TAXON_ANCESTORS = set()

#join codes in order
def join_code_parts(codes):
    return '; '.join((normalize_ontology_code(input_value) if input_value else 'unknown' for input_value in codes)) or 'unknown'

#align labels and ontology codes
def repair_one_pair(value: str, code: str, ontology: Ontology) -> str:
    terms = split_multi(value)
    if not terms or is_missing(value):
        return 'unknown'
    codes = split_multi(code)
    aligned = len(codes) == len(terms)
    results = []
    for component_index, name in enumerate(terms):
        if is_missing(name):
            results.append('unknown')
            continue
        actual = ontology.exact_code(name)
        existing = ontology.valid_code(codes[component_index]) if aligned else None
        if actual in ONTOLOGY_ROOTS:
            actual = None
        if existing in ONTOLOGY_ROOTS:
            existing = None
        results.append(actual or existing or 'unknown')
    return join_code_parts(results)

#split composite cell line names
def cell_line_components(value, cell_line_database):
    value = text(value).rstrip('*').strip()
    if cell_line_database.exact_human_alias(value):
        return [value]
    return split_multi(value)

#align cell names and accessions
def repair_cellosaurus_pair(value: str, code: str, cell_line_database: CellosaurusDB) -> str:
    if is_missing(value) or canon(value) == 'primary tissue':
        return 'unknown'
    names = cell_line_components(value, cell_line_database)
    codes = split_multi(code)
    aligned = len(names) == len(codes)
    results = []
    for component_index, name in enumerate(names):
        if is_missing(name) or canon(name) == 'primary tissue':
            results.append('unknown')
            continue
        exact = cell_line_database.exact_human_alias(name)
        current = cell_line_database.human_code(codes[component_index]) if aligned else None
        results.append(exact or current or 'unknown')
    return join_code_parts(results)

#filter anatomy by species
def human_taxon_filter(ontology: Ontology, basic_path: Path, ncbitaxon_path: Path):
    global ACTIVE_HUMAN_UBERON, BASIC_UBERON_EXACT, HUMAN_TAXON_ANCESTORS
    if not basic_path.exists() or not ncbitaxon_path.exists():
        raise FileNotFoundError('UBERON and NCBITaxon references must be present')
    parent_taxon = {}
    current_term = None
    with ncbitaxon_path.open(encoding='utf-8', errors='replace') as input_stream:
        for line in input_stream:
            if line.startswith('[Term]'):
                if current_term is not None:
                    parent_taxon[current_term[0]] = current_term[1]
                current_term = ['', '']
            elif current_term is not None and line.startswith('id: NCBITaxon:'):
                current_term[0] = line[4:].strip()
            elif current_term is not None and line.startswith('is_a: NCBITaxon:'):
                current_term[1] = line[6:].split(' !', 1)[0].strip()
    if current_term is not None and current_term[0]:
        parent_taxon[current_term[0]] = current_term[1]
    ancestors = {'NCBITaxon:9606'}
    current_taxon = 'NCBITaxon:9606'
    for unused_value in range(100):
        current_taxon = parent_taxon.get(current_taxon)
        if not current_taxon or current_taxon in ancestors:
            break
        ancestors.add(current_taxon)
    HUMAN_TAXON_ANCESTORS = ancestors
    constraints = defaultdict(lambda: {'only': set(), 'never': set(), 'parent': set()})
    labels = defaultdict(set)
    current_term = None
    for line in basic_path.open(encoding='utf-8', errors='replace'):
        line = line.strip()
        if line == '[Term]':
            current_term = None
        elif line.startswith('id: UBERON:'):
            current_term = line[4:].strip()
        elif current_term is not None and line.startswith('name: '):
            labels[canon(line[6:])].add(current_term)
        elif current_term is not None and line.startswith('is_a: UBERON:'):
            constraints[current_term]['parent'].add(line[6:].split(' !', 1)[0].strip())
        elif current_term is not None and ('only_in_taxon' in line or 'never_in_taxon' in line):
            terms = re.findall('NCBITaxon[:_](\\d+)', line)
            for taxon_code in terms:
                constraints[current_term]['only' if 'only_in_taxon' in line else 'never'].add('NCBITaxon:' + taxon_code)
    BASIC_UBERON_EXACT = dict(labels)
    memo = {}

    #check inherited species restrictions
    def allowed_taxon(code, stack=frozenset()):
        if code in memo:
            return memo[code]
        if code in stack:
            return True
        term_constraints = constraints.get(code, {})
        only = term_constraints.get('only', set())
        never = term_constraints.get('never', set())
        allowed = not (any((taxon_code not in ancestors for taxon_code in only)) or any((taxon_code in ancestors for taxon_code in never)))
        if allowed:
            allowed = all((allowed_taxon(parent_code, stack | {code}) for parent_code in term_constraints.get('parent', set())))
        memo[code] = allowed
        return allowed
    discarded = {code for code in ontology.allowed if code in KNOWN_NONHUMAN_ANATOMY or not allowed_taxon(code)}
    ontology.allowed.difference_update(discarded)
    ontology.exact_index = {term_name: ids & ontology.allowed for term_name, ids in ontology.exact_index.items() if ids & ontology.allowed}
    ontology.alt_to_primary = {alternative_code: primary_code for alternative_code, primary_code in ontology.alt_to_primary.items() if primary_code in ontology.allowed}
    ACTIVE_HUMAN_UBERON = ontology
    COUNTS['taxon_excluded_uberon_codes'] = len(discarded)
    print('[TAXON] human taxon ancestors=', len(ancestors), 'excluded=', len(discarded))

#restrict ontology to human terms
def restrict_other_ontology_to_human_taxa(ontology, obo_path):
    prefix = ontology.name.upper()
    relations = defaultdict(lambda: {'only': set(), 'never': set(), 'parent': set()})
    current_term = None
    for line in obo_path.open(encoding='utf-8', errors='replace'):
        line = line.strip()
        if line == '[Term]':
            current_term = None
        elif line.startswith('id: ' + prefix + ':'):
            current_term = line[4:].strip()
        elif current_term and line.startswith('is_a: ' + prefix + ':'):
            relations[current_term]['parent'].add(line[6:].split(' !', 1)[0].strip())
        elif current_term and ('only_in_taxon' in line or 'never_in_taxon' in line):
            for taxid in re.findall('NCBITaxon[:_](\\d+)', line):
                relations[current_term]['only' if 'only_in_taxon' in line else 'never'].add('NCBITaxon:' + taxid)
    cache = {}

    #check term species constraints
    def permitted(code, visited=frozenset()):
        if code in cache:
            return cache[code]
        if code in visited:
            return True
        term_constraints = relations.get(code, {})
        allowed = not any((input_value not in HUMAN_TAXON_ANCESTORS for input_value in term_constraints.get('only', set()))) and (not any((input_value in HUMAN_TAXON_ANCESTORS for input_value in term_constraints.get('never', set()))))
        if allowed:
            allowed = all((permitted(parent_code, visited | {code}) for parent_code in term_constraints.get('parent', set())))
        cache[code] = allowed
        return allowed
    excluded = {primary_code for primary_code in ontology.allowed if not permitted(primary_code)}
    ontology.allowed.difference_update(excluded)
    ontology.exact_index = {term_name: ids & ontology.allowed for term_name, ids in ontology.exact_index.items() if ids & ontology.allowed}
    ontology.alt_to_primary = {alternative_code: primary_code for alternative_code, primary_code in ontology.alt_to_primary.items() if primary_code in ontology.allowed}
    COUNTS['taxon_excluded_' + prefix + '_codes'] = len(excluded)
    print('[TAXON]', prefix, 'taxon-incompatible entries excluded:', len(excluded))

#detect nonhuman anatomy
def is_anatomically_nonhuman(term, code):
    code = normalize_ontology_code(code)
    if code in KNOWN_NONHUMAN_ANATOMY:
        return True
    if code.startswith('UBERON:') and ACTIVE_HUMAN_UBERON is not None and (code not in ACTIVE_HUMAN_UBERON.allowed):
        return True
    anatomical_label = canon(term)
    basic = BASIC_UBERON_EXACT.get(anatomical_label, set())
    if basic and ACTIVE_HUMAN_UBERON is not None and (not basic & ACTIVE_HUMAN_UBERON.allowed):
        return True
    return False

#identify blood sample organ
def apply_blood_sample_guard(metadata, uberon, audit):
    site_text = canon_series(metadata['biopsy_site']).isin(BLOOD_SITE_TERMS)
    site_code = metadata['bs_uberon_code'].map(lambda input_value: bool(set(split_multi(input_value)) & BLOOD_UBERON_CODES))
    masks = site_text | site_code
    fill = masks & missing_mask(metadata['organ'])
    for row_index in metadata.index[fill]:
        old = metadata.at[row_index, 'organ']
        prior_code = metadata.at[row_index, 'organ_uberon_code']
        metadata.at[row_index, 'organ'] = 'blood'
        metadata.at[row_index, 'organ_uberon_code'] = 'UBERON:0000178'
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='biological_consistency', source='blood_sample_guard', column='organ', old_value=old, new_value='blood', old_code=prior_code, new_code='UBERON:0000178', action='INFER_IF_MISSING', reason='Explicit blood sample and missing organ; never overwrite informative anatomy')
    COUNTS['blood_guard_filled_missing_organ'] = int(fill.sum())
    COUNTS['blood_guard_existing_organs_preserved'] = int((masks & ~missing_mask(metadata['organ'])).sum())

#validate anatomical annotations
def validate_anatomical_domain(metadata, uberon, audit):
    for value_col, code_col in [('biopsy_site', 'bs_uberon_code'), ('organ', 'organ_uberon_code')]:
        combinations = metadata[[value_col, code_col]].drop_duplicates()
        transformations = {}
        for unused_value, annotation_pair in combinations.iterrows():
            names = split_multi(annotation_pair[value_col])
            codes = split_multi(annotation_pair[code_col])
            aligned = len(names) == len(codes)
            if not names:
                continue
            bad_text = [is_anatomically_nonhuman(anatomical_name, '') for anatomical_name in names]
            bad_code = [is_anatomically_nonhuman('', codes[component_index] if aligned else '') for component_index in range(len(names))]
            if any(bad_text) or any(bad_code):
                kept = [(anatomical_name, 'unknown' if bad_code[component_index] or not aligned else codes[component_index]) for component_index, anatomical_name in enumerate(names) if not bad_text[component_index]]
                transformations[annotation_pair[value_col], annotation_pair[code_col]] = ('; '.join((anatomical_name for anatomical_name, annotation_code in kept)) or 'unknown', join_code_parts([annotation_code for anatomical_name, annotation_code in kept]) if kept else 'unknown')
        for (old, prior_code), (new, updated_code) in transformations.items():
            mask = (metadata[value_col] == old) & (metadata[code_col] == prior_code)
            for row_index in metadata.index[mask]:
                audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='human_anatomy_validation', source='UBERON/NBITaxon', column=value_col, old_value=old, new_value=new, old_code=prior_code, new_code=updated_code, action='REJECT_NONHUMAN', reason='nonhuman anatomical identity or taxon constraint')
            metadata.loc[mask, value_col] = new
            metadata.loc[mask, code_col] = updated_code
            COUNTS['nonhuman_anatomy_rejections'] += int(mask.sum())

#list cancer cell lines
def export_cellosaurus_cancer_inventories(metadata, cell_line_database):
    output = OUTPUT_DIR / 'Cellosaurus_human_cancer_reference_inventory.csv.gz'
    source_records = [{'cellosaurus_code': cell_entry.accession, 'cell_line_name': cell_entry.identifier, 'category_CA': cell_entry.category, 'is_definitively_cancer': canon(cell_entry.category) == 'cancer cell line', 'human_taxids': ';'.join(sorted(cell_entry.taxids))} for cell_entry in cell_line_database.entries.values() if cell_entry.strict_human_for_propagation]
    all_human = pandas.DataFrame(source_records)
    all_human['cancer_status_CA'] = all_human['is_definitively_cancer'].map({True: 'CANCER_CONFIRMED', False: 'NOT_ASSERTED'})
    all_human.to_csv(OUTPUT_DIR / 'Cellosaurus_human_all_category_inventory.csv.gz', index=False, compression='gzip')
    all_human.loc[all_human.is_definitively_cancer].to_csv(output, index=False, compression='gzip')
    print('[CELLOSAURUS] reference strict-human=', len(source_records), 'CA cancer=', sum((input_value['is_definitively_cancer'] for input_value in source_records)))
    source_records = []
    for code, group in metadata.groupby('cellosaurus_code', sort=False):
        category = '; '.join(sorted({cell_line_database.entries[lookup_key].category for lookup_key in split_multi(code) if lookup_key in cell_line_database.entries}))
        cancer = all((lookup_key in cell_line_database.entries and cell_line_database.entries[lookup_key].strict_human_for_propagation and (canon(cell_line_database.entries[lookup_key].category) == 'cancer cell line') for lookup_key in split_multi(code))) if not is_missing(code) else False
        source_records.append({'cellosaurus_code': code, 'category_CA': category, 'cancer_status_CA': 'CANCER_CONFIRMED' if cancer else 'NOT_ASSERTED', 'n_runs': len(group), 'is_cancer_false_runs': int((group.is_cancer == 'false').sum()), 'is_cancer_unknown_runs': int((group.is_cancer == 'unknown').sum())})
    pandas.DataFrame(source_records).to_csv(OUTPUT_DIR / 'Cellosaurus_cancer_observed.csv.gz', index=False, compression='gzip')

#correct cell line cancer status
def correct_is_cancer_from_cellosaurus(metadata, cell_line_database, audit):

    #identify cancer cell lines
    def cancer_code(cell_line_codes):
        codes = split_multi(cell_line_codes)
        return bool(codes) and all((annotation_code in cell_line_database.entries and cell_line_database.entries[annotation_code].strict_human_for_propagation and (canon(cell_line_database.entries[annotation_code].category) == 'cancer cell line') for annotation_code in codes))
    positive = {code: cancer_code(code) for code in metadata.cellosaurus_code.drop_duplicates()}
    mask = metadata.cellosaurus_code.map(positive) & metadata.is_cancer.ne('true')
    for row_index in metadata.index[mask]:
        old = metadata.at[row_index, 'is_cancer']
        metadata.at[row_index, 'is_cancer'] = 'true'
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='cancer_validation', source='Cellosaurus CA', column='is_cancer', old_value=old, new_value='true', action='NORMALIZE', reason='All identified strictly human lines have CA=Cancer cell line; no inference from DI alone', details='cellosaurus_code=' + metadata.at[row_index, 'cellosaurus_code'])
    COUNTS['is_cancer_corrected_from_CVCL_CA'] = int(mask.sum())
TIME_UNITS = {'seconds': 's', 'second': 's', 'sec': 's', 'secs': 's', 's': 's', 'minutes': 'min', 'minute': 'min', 'mins': 'min', 'min': 'min', 'hours': 'h', 'hour': 'h', 'hrs': 'h', 'hr': 'h', 'h': 'h', 'days': 'd', 'day': 'd', 'd': 'd', 'weeks': 'wk', 'week': 'wk', 'wks': 'wk', 'wk': 'wk', 'w': 'wk', 'months': 'mo', 'month': 'mo', 'mos': 'mo', 'mo': 'mo', 'years': 'y', 'year': 'y', 'yrs': 'y', 'yr': 'y', 'y': 'y'}
TIME_PATTERN = re.compile('(?<!\\w)(\\d+(?:[.,]\\d+)?)\\s*(years?|yrs?|yr|y|months?|mos?|mo|weeks?|wks?|wk|w|days?|d|hours?|hrs?|hr|h|minutes?|mins?|min|seconds?|secs?|sec|s)(?!\\w)', re.I)

#standardize duration labels
def normalize_time_value(annotation_value):
    if is_missing(annotation_value):
        return annotation_value
    duration_text = text(annotation_value)
    if ';' in duration_text:
        return '; '.join((normalize_time_value(duration_component) for duration_component in split_multi(duration_text)))
    matches = list(TIME_PATTERN.finditer(duration_text))
    if not matches:
        return annotation_value
    residual = TIME_PATTERN.sub('', duration_text)
    residual = re.sub('(?i)\\b(?:and|et)\\b', '', residual)
    residual = re.sub('[\\s,\\+&/]+', '', residual)
    if residual:
        return annotation_value
    results = []
    for pattern_match in matches:
        from decimal import Decimal
        amount = pattern_match.group(1).replace(',', '.')
        amount = format(Decimal(amount).normalize(), 'f')
        unit = TIME_UNITS.get(canon(pattern_match.group(2)))
        if not unit:
            return annotation_value
        results.append(amount + unit)
    return ' '.join(results)

#standardize treatment durations
def normalize_treatment_time_column(metadata, audit):
    counts = metadata.treatment_time.value_counts(dropna=False)
    table = {annotation_value: normalize_time_value(annotation_value) for annotation_value in counts.index}
    pandas.DataFrame([{'original': annotation_value, 'normalized': normalized_value, 'n_runs': int(counts[annotation_value]), 'changed': annotation_value != normalized_value} for annotation_value, normalized_value in table.items()]).to_csv(OUTPUT_DIR / 'AUDIT_treatment_time_unique_map.csv', index=False)
    old = metadata.treatment_time.copy()
    new = old.map(table)
    changed = old != new
    metadata.loc[changed, 'treatment_time'] = new[changed]
    for row_index in metadata.index[changed]:
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='time_unit_normalization', source='deterministic', column='treatment_time', old_value=old.at[row_index], new_value=new.at[row_index], action='NORMALIZE', reason='same time quantities; normalized only exact unambiguous duration syntax')
    COUNTS['treatment_time_unit_changes'] = int(changed.sum())

#align treatment related fields
def harmonize_treatment_ancillaries(metadata, audit):
    require = metadata.treatment.str.strip().str.casefold().isin(MISSING_VALUES | {'untreated', 'without treatment', 'no treatment', 'not treated', 'not applicable'})
    for column in ('treatment_time', 'response'):
        mask = require & metadata[column].ne('not applicable')
        for row_index in metadata.index[mask]:
            original = metadata.at[row_index, column]
            metadata.at[row_index, column] = 'not applicable'
            audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='treatment_dependency', source='user_rule', column=column, old_value=original, new_value='not applicable', action='NORMALIZE', reason='treatment unknown/absent/no treatment; dependent field not interpretable', details='treatment=' + metadata.at[row_index, 'treatment'])
        COUNTS['treatment_dependency_' + column] = int(mask.sum())
    for column in ('treatment_time', 'response'):
        mask = ~require & metadata[column].eq('not applicable')
        for row_index in metadata.index[mask]:
            metadata.at[row_index, column] = 'unknown'
            audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='treatment_dependency', source='user_rule', column=column, old_value='not applicable', new_value='unknown', action='NORMALIZE', reason='Treatment is explicitly known: missing ancillary metadata is unknown, not NA', details='treatment=' + metadata.at[row_index, 'treatment'])
        COUNTS['treatment_known_NA_to_unknown_' + column] = int(mask.sum())
    if int(metadata.treatment_time.eq('not applicable').sum()) != int(metadata.response.eq('not applicable').sum()):
        BLOCKERS.append('Ancillary NA counts diverged after treatment-dependency enforcement')

#standardize biopsy types
def normalize_biopsy_type(metadata, audit):
    mapping = {'metastatic': 'metastasis', 'metastasizing': 'metastasis', 'meta': 'metastasis', 'tumor': 'primary'}
    mask = metadata.biopsy_type.str.strip().str.rstrip('*').str.strip().str.casefold().isin(mapping)
    for row_index in metadata.index[mask]:
        old = metadata.at[row_index, 'biopsy_type']
        new = mapping[canon(old.rstrip('*').strip())]
        if old.endswith('*'):
            new = add_star(new)
        if old == new:
            continue
        metadata.at[row_index, 'biopsy_type'] = new
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='closed_vocabulary', source='user_rule', column='biopsy_type', old_value=old, new_value=new, action='NORMALIZE', reason='approved biopsy type normalization')
    COUNTS['biopsy_type_normalized'] = int(mask.sum())

#extract upper age estimate
def age_years_high(annotation_value):
    for input_value in split_multi(annotation_value):
        pattern_match = re.match('^(\\d{1,4})\\s*Y(?=\\d+(?:MO|D)|\\*|$)', input_value, re.I)
        if pattern_match and int(pattern_match.group(1)) >= 120:
            return int(pattern_match.group(1))
    return None

#locate raw sample evidence
def find_raw_sra_evidence():
    options = [RESULTS_ROOT / 'raw_sra_sample_evidence_by_run.csv.gz', RESULTS_ROOT / 'llm_review' / 'raw_sra_sample_evidence_by_run.csv.gz', RESULTS_ROOT / 'audit' / 'raw_sra_sample_evidence_by_run.csv.gz']
    for path in options:
        if path.is_file():
            return path
    candidates = list(RESULTS_ROOT.glob('**/raw_sra_sample_evidence_by_run.csv.gz'))
    return candidates[0] if len(candidates) == 1 else None

#synchronize annotations and codes
def synchronize_all_ontology_pairs(metadata, audit, uberon, doid, cell_ontology, cellosaurus):
    for name, code, reference_ontology in [('biopsy_site', 'bs_uberon_code', uberon), ('organ', 'organ_uberon_code', uberon), ('cell_type', 'cl_code', cell_ontology), ('disease', 'do_code', doid)]:
        repair_ontology_column(metadata, name, code, reference_ontology, audit)
    repair_cellosaurus_codes(metadata, cellosaurus, audit)

#export biological review tables
def save_publication_review_tables(metadata):
    contradictions = canon_series(metadata.disease).eq('healthy') & canon_series(metadata.is_cancer).eq('true')
    metadata.loc[contradictions, ['run_accession', 'cell_line', 'cellosaurus_code', 'cell_type', 'biopsy_site', 'organ', 'disease', 'is_cancer']].to_csv(OUTPUT_DIR / 'QA_healthy_disease_vs_cancer_true.csv.gz', index=False, compression='gzip')
    COUNTS['healthy_disease_cancer_true_ambiguous'] = int(contradictions.sum())
    for field_value, code in CODE_FIELD.items():
        names = metadata[field_value].map(lambda input_value: cell_line_components(input_value, HUMAN_CELL_LINE_REFERENCE) if field_value == 'cell_line' and HUMAN_CELL_LINE_REFERENCE else split_multi(input_value))
        codes = metadata[code].map(split_multi)
        bad = [len(annotation_label) != len(ontology_code) and (not (len(annotation_label) == 1 and is_missing(annotation_label[0]) and (len(ontology_code) == 1) and is_missing(ontology_code[0]))) for annotation_label, ontology_code in zip(names, codes)]
        if any(bad):
            metadata.loc[bad, ['run_accession', field_value, code]].to_csv(OUTPUT_DIR / ('QA_composite_' + field_value + '.csv.gz'), compression='gzip', index=False)
    blood = canon_series(metadata.biopsy_site).isin(BLOOD_SITE_TERMS)
    discord = blood & ~missing_mask(metadata.organ) & ~canon_series(metadata.organ).eq('blood')
    metadata.loc[discord, ['run_accession', 'biopsy_site', 'bs_uberon_code', 'organ', 'organ_uberon_code', 'disease']].to_csv(OUTPUT_DIR / 'QA_blood_site_preserved_specific_organ.csv.gz', index=False, compression='gzip')
    COUNTS['blood_sample_specific_organs_preserved_for_review'] = int(discord.sum())
MISSING_VALUES.update({'not applicable', 'no treatment', 'untreated', 'not treated', 'without treatment'})
REFERENCE_CHECK_COUNTS = Counter()
RAW_AGE_AUDIT = []
HUMAN_CL = None
HUMAN_DOID = None
HUMAN_CELL_LINE_REFERENCE = None
ORGAN_GRAPH = None

#register biological references
def set_references(uberon, cell_ontology, doid, cell_line_database):
    global HUMAN_CL, HUMAN_DOID, HUMAN_CELL_LINE_REFERENCE
    HUMAN_CL = cell_ontology
    HUMAN_DOID = doid
    HUMAN_CELL_LINE_REFERENCE = cell_line_database

#revert nonhuman matches
def guard_human_normalizations(metadata, original, audit, stage):
    for field in ('biopsy_site', 'organ', 'cell_line', 'cell_type', 'disease'):
        ontology_field_name = CODE_FIELD[field]
        candidates = (metadata[field] != original[field]) | (metadata[ontology_field_name] != original[ontology_field_name])
        if field == 'cell_line':
            source_nonhuman = original.loc[candidates, field].map(lambda input_value: species_incompatible('cell_line', input_value))
            source_mask = pandas.Series(False, index=metadata.index)
            source_mask.loc[source_nonhuman.index] = source_nonhuman
            altered = candidates & source_mask
            for row_index in metadata.index[altered]:
                audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='human_taxon', source=stage, column='cell_line', old_value=metadata.at[row_index, 'cell_line'], new_value=original.at[row_index, 'cell_line'], action='REVERT_NONHUMAN_MAPPING', reason='Original Cellosaurus identity nonhuman only')
            metadata.loc[altered, field] = original.loc[altered, field].to_numpy()
            metadata.loc[altered, ontology_field_name] = 'unknown'
            candidates = candidates & ~altered
            REFERENCE_CHECK_COUNTS['original_nonhuman_cell_line_normalization_prevented'] += int(altered.sum())
        pairs = metadata.loc[candidates, [field, ontology_field_name]].drop_duplicates()
        bad = set()
        for annotation_value, annotation_code in pairs.itertuples(index=False, name=None):
            if species_incompatible(field, annotation_value, annotation_code):
                bad.add((annotation_value, annotation_code))
        if not bad:
            continue
        for annotation_value, annotation_code in bad:
            mask = candidates & metadata[field].eq(annotation_value) & metadata[ontology_field_name].eq(annotation_code)
            for row_index in metadata.index[mask]:
                old = original.at[row_index, field]
                audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='human_taxon', source=stage, column=field, old_value=annotation_value, new_value=old, old_code=annotation_code, new_code=original.at[row_index, ontology_field_name], action='REVERT_NONHUMAN_MAPPING', reason='Candidate was not valid as human; retain original information')
            metadata.loc[mask, field] = original.loc[mask, field].to_numpy()
            metadata.loc[mask, ontology_field_name] = original.loc[mask, ontology_field_name].to_numpy()
            REFERENCE_CHECK_COUNTS['nonhuman_mappings_reverted'] += int(mask.sum())

#build anatomical hierarchy
def build_organ_graph(obo):
    global ORGAN_GRAPH
    graph = defaultdict(list)
    type_parents = defaultdict(list)
    current = None
    with obo.open(encoding='utf8', errors='replace') as file_handle:
        for raw in file_handle:
            line = raw.strip()
            if line == '[Term]':
                current = None
            elif line.startswith('id: UBERON:'):
                current = line[4:].strip()
            elif current and line.startswith('is_a: UBERON:'):
                parent = line[6:].split(' !', 1)[0].strip()
                graph[current].append(parent)
                type_parents[current].append(parent)
            elif current and line.startswith('relationship: part_of UBERON:'):
                graph[current].append(line.split('part_of ', 1)[1].split(' !', 1)[0].strip())
    ORGAN_GRAPH = {'all': dict(graph), 'types': dict(type_parents), 'memo': {}}
    print('[NORMALIZATION] UBERON anatomical graph:', len(graph), 'source terms', flush=True)

#find organ containing site
def organ_for_site(site_code, uberon):
    site_code = normalize_ontology_code(site_code)
    if uberon.valid_code(site_code) is None or is_anatomically_nonhuman('', site_code):
        return None
    if not ORGAN_GRAPH:
        return None
    memo = ORGAN_GRAPH['memo']
    if site_code in memo:
        return memo[site_code]
    graph = ORGAN_GRAPH['all']
    types = ORGAN_GRAPH['types']
    root = 'UBERON:0000062'
    queue = deque([(site_code, 0)])
    seen = {site_code}
    candidates = []
    #search nearby anatomical ancestors first
    while queue:
        queued_site = queue.popleft()
        node = queued_site[0]
        distance = queued_site[1]
        if distance > 12:
            break
        if node != root and node in uberon.allowed:
            stack = list(types.get(node, []))
            found = set()
            while stack and len(found) < 1000:
                ancestor_node = stack.pop()
                if ancestor_node in found:
                    continue
                found.add(ancestor_node)
                if ancestor_node != root:
                    stack.extend(types.get(ancestor_node, []))
            if root in found:
                candidates.append((distance, node))
        for parent_code in graph.get(node, []):
            if parent_code not in seen:
                seen.add(parent_code)
                queue.append((parent_code, distance + 1))
    if not candidates:
        memo[site_code] = None
        return None
    depth = min((candidate_distance for candidate_distance, unused_value in candidates))
    close = {candidate_organ for candidate_distance, candidate_organ in candidates if candidate_distance == depth}
    if len(close) != 1:
        memo[site_code] = None
        return None
    memo[site_code] = next(iter(close))
    return memo[site_code]

#infer organ from biopsy
def infer_organ_from_biopsy(metadata, uberon, audit):
    mask = missing_mask(metadata.organ) & ~missing_mask(metadata.biopsy_site) & ~canon_series(metadata.biopsy_type).isin({'metastasis', 'metastatic', 'metastasizing', 'meta'})
    pair = metadata.loc[mask, ['biopsy_site', 'bs_uberon_code']].drop_duplicates()
    mapping = {}
    for value, code in pair.itertuples(index=False, name=None):
        names = split_multi(value)
        codes = split_multi(code)
        if len(names) != len(codes) or not names:
            continue
        result = []
        for name, annotation_code in zip(names, codes):
            inferred = organ_for_site(annotation_code, uberon)
            if not inferred or is_missing(name) or is_anatomically_nonhuman(name, annotation_code):
                result = []
                break
            result.append(inferred)
        if result:
            unique = list(dict.fromkeys(result))
            mapping[value, code] = ('; '.join((uberon.label(annotation_code) or 'unknown' for annotation_code in unique)), join_code_parts(unique))
    for (value, code), (new_name, new_code) in mapping.items():
        targets = mask & metadata.biopsy_site.eq(value) & metadata.bs_uberon_code.eq(code)
        for row_index in metadata.index[targets]:
            audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='biopsy_to_organ', source='UBERON is_a/part_of', column='organ', old_value=metadata.at[row_index, 'organ'], new_value=new_name, old_code=metadata.at[row_index, 'organ_uberon_code'], new_code=new_code, action='INFER_IF_MISSING', reason='Direct sampled organ; non-metastatic biopsy and unambiguous human UBERON organ')
        metadata.loc[targets, 'organ'] = new_name
        metadata.loc[targets, 'organ_uberon_code'] = new_code
        REFERENCE_CHECK_COUNTS['organs_inferred_unambiguously'] += int(targets.sum())
    REFERENCE_CHECK_COUNTS['site_filled_organ_still_missing'] = int((missing_mask(metadata.organ) & ~missing_mask(metadata.biopsy_site)).sum())

#recover explicit cell types
def recover_explicit_cell_type(metadata, original, cell_ontology, cell_line_database, audit):
    indices = metadata.index[missing_mask(metadata.cell_type) & ~missing_mask(original.cell_type)]
    accepted = {}
    rejected = Counter()
    for value in original.loc[indices, 'cell_type'].drop_duplicates():
        cell_type_label = canon(value).rstrip('*').strip()
        if not re.fullmatch('[a-z][a-z0-9 /+,.()\\-]{2,70}\\s+cells?', cell_type_label) or any((excluded_label in cell_type_label for excluded_label in ('cell culture', 'cell line', 'cell suspension', 'cell pellet', 'cell sorting', 'single cell', 'cell sequencing', 'cell count', 'cell differentiation', 'cell isolation', ' cell assay'))):
            rejected['not_an_explicit_cell_type'] += 1
            continue
        code = cell_ontology.exact_code(value) or 'unknown'
        if species_incompatible('cell_type', value, code):
            rejected['not_human_compatible'] += 1
            continue
        accepted[value] = code
    for annotation_value, code in accepted.items():
        matches = indices[original.loc[indices, 'cell_type'].eq(annotation_value)]
        for row_index in matches:
            audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='explicit_cell_type_recovery', source='Stage1 explicit cell identity', column='cell_type', old_value=metadata.at[row_index, 'cell_type'], new_value=annotation_value, old_code=metadata.at[row_index, 'cl_code'], new_code=code, action='RECOVER_FROM_STAGE1', reason='Explicit non-procedural cell type was removed by normalization')
        metadata.loc[matches, 'cell_type'] = annotation_value
        metadata.loc[matches, 'cl_code'] = code
        REFERENCE_CHECK_COUNTS['cell_type_explicit_recovered'] += len(matches)
    print('[NORMALIZATION] Recovered explicit Stage1 cell types:', REFERENCE_CHECK_COUNTS['cell_type_explicit_recovered'], 'rejected vocabulary forms:', dict(rejected), flush=True)

#check healthy cancer conflicts
def conservative_healthy_cancer(metadata, cell_line_database, doid, audit):
    subset = metadata.index[canon_series(metadata.disease).eq('healthy') & canon_series(metadata.is_cancer).eq('true')]
    for row_index in subset:
        codes = split_multi(metadata.at[row_index, 'cellosaurus_code'])
        confirmed = bool(codes) and all((annotation_code in cell_line_database.entries and cell_line_database.entries[annotation_code].strict_human_for_propagation and (canon(cell_line_database.entries[annotation_code].category) == 'cancer cell line') for annotation_code in codes))
        if not confirmed:
            REFERENCE_CHECK_COUNTS['healthy_cancer_true_requires_context_review'] += 1
            continue
        candidates = set()
        for cellosaurus_accessions_string in codes:
            for label, code in cell_line_database.entries[cellosaurus_accessions_string].diseases:
                valid = doid.valid_code(code)
                if valid and valid not in ONTOLOGY_ROOTS and (not is_missing(label)):
                    candidates.add((label, valid))
        distinct_codes = {annotation_code for unused_value, annotation_code in candidates}
        if len(distinct_codes) == 1:
            target_code = next(iter(distinct_codes))
            target_label = doid.label(target_code) or next(iter(candidates))[0]
            target_value = add_star(target_label)
            REFERENCE_CHECK_COUNTS['healthy_to_explicit_cellosaurus_DI'] += 1
        else:
            target_value = 'unknown'
            target_code = 'unknown'
            REFERENCE_CHECK_COUNTS['healthy_to_unknown_confirmed_cancer'] += 1
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='healthy_cancer_review', source='strict-human Cellosaurus CA/DI', column='disease', old_value='healthy', new_value=target_value, old_code=metadata.at[row_index, 'do_code'], new_code=target_code, action='NORMALIZE' if target_code != 'unknown' else 'UNKNOWN', reason='Cancer is confirmed by CA; cannot retain healthy in disease without context')
        metadata.at[row_index, 'disease'] = target_value
        metadata.at[row_index, 'do_code'] = target_code

#verify extreme reported ages
def validate_extreme_ages(metadata, audit):
    high = metadata.age.map(age_years_high)
    row_indices = metadata.index[high.notna()]
    if len(row_indices) == 0:
        return
    raw = find_raw_sra_evidence()
    evidence = {}
    ids = set(metadata.loc[row_indices, 'run_accession'])
    if raw:
        headers = pandas.read_csv(raw, nrows=0).columns.tolist()
        run_accession_column = next((column_label for column_label in headers if canon(column_label) in {'run_accession', 'run', 'accession'}), None)
        fields = [column_label for column_label in headers if 'age' in canon(column_label) and column_label != run_accession_column]
        if run_accession_column and fields:
            for batch in pandas.read_csv(raw, usecols=[run_accession_column] + fields, dtype=str, keep_default_na=False, chunksize=40000):
                for row in batch.loc[batch[run_accession_column].isin(ids), [run_accession_column] + fields].itertuples(index=False, name=None):
                    evidence[row[0]] = ' | '.join((str(input_value) for input_value in row[1:]))
    for row_index in row_indices:
        reported_years = int(high.at[row_index])
        raw_field_text = evidence.get(metadata.at[row_index, 'run_accession'], '')
        search_pattern = re.compile('(?i)(?:\\bage\\s*[:=]\\s*' + str(reported_years) + '\\s*(?:years?|yrs?|yr|y)?\\b|\\b' + str(reported_years) + '\\s*(?:years?|yrs?|yr|y)\\b)')
        good = reported_years <= 124 and bool(search_pattern.search(raw_field_text))
        if not good:
            old = metadata.at[row_index, 'age']
            metadata.at[row_index, 'age'] = 'unknown'
            audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='age_raw', source=str(raw) if raw else 'NO_RAW', column='age', old_value=old, new_value='unknown', action='UNKNOWN', reason='Age >=120 requires plausible direct age evidence; 125+ considered invalid as stated')
            REFERENCE_CHECK_COUNTS['extreme_ages_rejected'] += 1
        else:
            REFERENCE_CHECK_COUNTS['extreme_ages_retained_with_explicit_RAW'] += 1
        RAW_AGE_AUDIT.append({'run_accession': metadata.at[row_index, 'run_accession'], 'age_before': int(reported_years), 'age_after': metadata.at[row_index, 'age'], 'raw_age_field': raw_field_text[:250], 'status': 'RETAIN' if good else 'UNKNOWN'})
    pandas.DataFrame(RAW_AGE_AUDIT).to_csv(OUTPUT_DIR / 'QA_extreme_age_RAW.csv.gz', index=False, compression='gzip')

#report label and code disagreements
def report_ontology_text_code_consistency(metadata, uberon, cell_ontology, doid, cell_line_database):
    rows = []
    for value_col, code_col, field_ontology in [('biopsy_site', 'bs_uberon_code', uberon), ('organ', 'organ_uberon_code', uberon), ('cell_type', 'cl_code', cell_ontology), ('disease', 'do_code', doid)]:
        unique = metadata[[value_col, code_col]].drop_duplicates()
        for value, rawcodes in unique.itertuples(index=False, name=None):
            names = split_multi(value)
            codes = split_multi(rawcodes)
            if len(names) != len(codes):
                rows.append((value_col, value, rawcodes, 'COMPOSITE_COUNT_MISMATCH'))
                continue
            for name, annotation_code in zip(names, codes):
                exact = field_ontology.exact_code(name)
                if exact and (not is_missing(annotation_code)) and (exact != normalize_ontology_code(annotation_code)):
                    rows.append((value_col, value, rawcodes, 'EXACT_NAME_CODE_DISAGREEMENT'))
    pandas.DataFrame(rows, columns=['column', 'value', 'code', 'reason']).to_csv(OUTPUT_DIR / 'QA_ontology_text_code_disagreements.csv.gz', index=False, compression='gzip')
    REFERENCE_CHECK_COUNTS['ontology_text_code_disagreements_unique_pairs'] = len(rows)

#report lost annotations
def report_coverage_losses(metadata, original):
    records = []
    for field in ('biopsy_site', 'organ', 'cell_type', 'cell_line', 'disease', 'treatment'):
        missing_now = missing_mask(metadata[field])
        previously = ~missing_mask(original[field])
        loses = missing_now & previously
        temporary_result = original.loc[loses, ['run_accession', field]].copy()
        if len(temporary_result):
            grouped = temporary_result.groupby(field)['run_accession'].agg(['size', 'first']).reset_index()
            for value, occurrence_count, example_accession in grouped.itertuples(index=False, name=None):
                records.append({'field': field, 'old_stage1_value': value, 'new_value': 'unknown', 'n_runs': int(occurrence_count), 'example_run': example_accession})
        REFERENCE_CHECK_COUNTS['stage1_to_missing_' + field] = int(loses.sum())
    pandas.DataFrame(records, columns=['field', 'old_stage1_value', 'new_value', 'n_runs', 'example_run']).to_csv(OUTPUT_DIR / 'QA_coverage_losses_vs_stage1.csv.gz', index=False, compression='gzip')
DIRECT_EVIDENCE_COUNTS = Counter()

#detect incompatible species
def species_incompatible(field, value, code='unknown'):
    components = split_multi(value)
    codes = split_multi(code)
    if field in ('biopsy_site', 'organ', 'cell_type', 'cell_line'):
        if any((re.search('(?i)\\b(?:mouse[- ]derived|murine|rattus norvegicus|zebrafish|danio rerio|drosophila melanogaster|mus musculus)\\b', input_value) for input_value in components)):
            return True
    if field in ('biopsy_site', 'organ'):
        return any((is_anatomically_nonhuman(annotation_value, codes[component_index] if component_index < len(codes) else 'unknown') for component_index, annotation_value in enumerate(components)))
    if field == 'cell_line' and HUMAN_CELL_LINE_REFERENCE is not None:
        return any((not is_missing(annotation_code) and HUMAN_CELL_LINE_REFERENCE.human_code(annotation_code) is None for annotation_code in codes))
    ontology = {'cell_type': HUMAN_CL, 'disease': HUMAN_DOID}.get(field)
    return bool(ontology and any((not is_missing(annotation_code) and annotation_code in ontology.terms and (annotation_code not in ontology.allowed) for annotation_code in codes)))

#review suspected nonhuman lines
def confirm_species_candidates(metadata, cell_line_database):
    counts = metadata[['cell_line', 'cellosaurus_code']].value_counts(dropna=False).reset_index(name='n_runs')
    records = []
    for value, cellosaurus_accessions_string, occurrence_count in counts.itertuples(index=False, name=None):
        if is_missing(value) or canon(value) == 'primary tissue':
            continue
        parts = split_multi(value)
        match = set()
        for part in parts:
            match.update(cell_line_database.alias_to_accessions.get(canon(part), set()))
        if not match:
            continue
        human = [lookup_key for lookup_key in match if lookup_key in cell_line_database.entries and cell_line_database.entries[lookup_key].strict_human_for_propagation]
        nonhuman = [lookup_key for lookup_key in match if lookup_key in cell_line_database.entries and (not cell_line_database.entries[lookup_key].strict_human_for_propagation)]
        if not nonhuman:
            continue
        identifier_exact = [lookup_key for lookup_key in nonhuman if any((canon(cell_line_database.entries[lookup_key].identifier) == canon(annotation_value) for annotation_value in parts))]
        ambiguous = len(match) > 1 or bool(human) or any((len(canon(input_value)) <= 3 for input_value in parts))
        strength = 'POSSIBLE_FOREIGN_IDENTITY' if identifier_exact and (not human) and (not ambiguous) else 'AMBIGUOUS_ALIAS_NOT_TAXON_EVIDENCE'
        records.append({'cell_line': value, 'current_cvcl': cellosaurus_accessions_string, 'n_runs': int(occurrence_count), 'candidate_nonhuman_CVCLs': '; '.join(sorted(nonhuman)), 'candidate_human_CVCLs': '; '.join(sorted(human)), 'evidence_class': strength, 'taxon_of_run': 'UNDETERMINED_FROM_LINE_NAME'})
    path = OUTPUT_DIR / 'QA_cell_line_species_candidates.csv.gz'
    pandas.DataFrame(records, columns=['cell_line', 'current_cvcl', 'n_runs', 'candidate_nonhuman_CVCLs', 'candidate_human_CVCLs', 'evidence_class', 'taxon_of_run']).to_csv(path, index=False, compression='gzip')
    DIRECT_EVIDENCE_COUNTS['cell_line_foreign_identity_candidate_rows'] = sum((species_record['n_runs'] for species_record in records if species_record['evidence_class'] == 'POSSIBLE_FOREIGN_IDENTITY'))
    DIRECT_EVIDENCE_COUNTS['cell_line_ambiguous_alias_rows'] = sum((species_record['n_runs'] for species_record in records if species_record['evidence_class'] == 'AMBIGUOUS_ALIAS_NOT_TAXON_EVIDENCE'))
    REFERENCE_CHECK_COUNTS['nonhuman_cell_line_names_runs'] = 0

#restore exact cell types
def restore_explicit_cl(metadata, original, cell_ontology, audit):
    mask = missing_mask(metadata.cell_type) & ~missing_mask(original.cell_type)
    values = original.loc[mask, 'cell_type'].value_counts()
    restored = []
    for field_value, occurrence_count in values.items():
        annotation_components = split_multi(field_value)
        if not annotation_components or any((is_missing(input_value) or species_incompatible('cell_type', input_value) for input_value in annotation_components)):
            continue
        code_parts = []
        for term in annotation_components:
            found = cell_ontology.exact_code(term.rstrip('*').strip())
            if not found or found in ONTOLOGY_ROOTS or cell_ontology.valid_code(found) is None:
                code_parts = []
                break
            code_parts.append(found)
        if code_parts:
            restored.append((field_value, join_code_parts(code_parts)))
    for field_value, code in restored:
        row_indices = metadata.index[mask & original.cell_type.eq(field_value)]
        for row_index in row_indices:
            audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='direct_cell_type_recovery', source='Stage1 + exact human CL', column='cell_type', old_value='unknown', new_value=field_value, old_code=metadata.at[row_index, 'cl_code'], new_code=code, action='RECOVER_FROM_STAGE1', reason='Explicit valid human CL name present before normalization')
        metadata.loc[row_indices, 'cell_type'] = field_value
        metadata.loc[row_indices, 'cl_code'] = code
        DIRECT_EVIDENCE_COUNTS['cell_type_exact_CL_restored'] += len(row_indices)

#restore organ from biopsy site
def restore_direct_organ_from_site(metadata, uberon, audit):
    primary = ~canon_series(metadata.biopsy_type).isin({'metastasis', 'metastatic', 'metastasizing', 'meta'})
    known = primary & ~missing_mask(metadata.biopsy_site) & ~missing_mask(metadata.organ)
    pairs = metadata.loc[known, ['biopsy_site', 'bs_uberon_code', 'organ', 'organ_uberon_code', 'study_accession']].copy()
    pairs['_site_key'] = pairs.biopsy_site.map(lambda input_value: canon(input_value.rstrip('*').strip()))
    pair_scores = []
    for (site, site_code_string), group in pairs.groupby(['_site_key', 'bs_uberon_code'], sort=False):
        parts = split_multi(site)
        codes = split_multi(site_code_string)
        if len(parts) != 1 or len(codes) != 1:
            continue
        name = parts[0].rstrip('*').strip()
        code = codes[0]
        if is_missing(code) or code not in uberon.allowed or is_anatomically_nonhuman(name, code):
            continue
        if canon(uberon.label(code) or '') != canon(name):
            continue
        if uberon.exact_code(name) != code:
            continue
        same = (canon_series(group.organ) == canon(name)) & (group.organ_uberon_code == code)
        supports = int(same.sum())
        denominator = len(group)
        studies = group.loc[same, 'study_accession'].nunique()
        ratio = supports / denominator if denominator else 0
        if supports >= 100 and studies >= 20 and (ratio >= 0.9):
            pair_scores.append({'biopsy_site': site, 'bs_uberon_code': code, 'support_runs': supports, 'all_known_runs': denominator, 'support_ratio': round(ratio, 6), 'support_studies': int(studies), 'inferred_organ': uberon.label(code) or name})
    info = {(canon(input_value['biopsy_site']), input_value['bs_uberon_code']): input_value for input_value in pair_scores}
    pandas.DataFrame(pair_scores, columns=['biopsy_site', 'bs_uberon_code', 'support_runs', 'all_known_runs', 'support_ratio', 'support_studies', 'inferred_organ']).to_csv(OUTPUT_DIR / 'QA_candidate_direct_organ_maps.csv', index=False)
    need = primary & missing_mask(metadata.organ) & ~missing_mask(metadata.biopsy_site)
    candidates = metadata.loc[need, ['biopsy_site', 'bs_uberon_code']].drop_duplicates()
    for site, code in candidates.itertuples(index=False, name=None):
        rule = info.get((canon(site.rstrip('*').strip()), code))
        if rule is None:
            continue
        mask = need & metadata.biopsy_site.eq(site) & metadata.bs_uberon_code.eq(code)
        for row_index in metadata.index[mask]:
            audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='site_to_organ', source='human UBERON exact label + study consensus', column='organ', old_value=metadata.at[row_index, 'organ'], new_value=rule['inferred_organ'], old_code=metadata.at[row_index, 'organ_uberon_code'], new_code=code, action='INFER_IF_MISSING', reason='Non-metastatic; exact site UBERON code; ' + str(rule['support_runs']) + ' supporting runs in ' + str(rule['support_studies']) + ' studies; ' + 'study consensus is not ground truth')
        metadata.loc[mask, 'organ'] = rule['inferred_organ']
        metadata.loc[mask, 'organ_uberon_code'] = code
        DIRECT_EVIDENCE_COUNTS['additional_organs_inferred_exact_site_study_consensus'] += int(mask.sum())

#check explicit malignant cells
def healthy_cancer_with_explicit_malignant_cell(metadata, audit):
    conflict = canon_series(metadata.disease).eq('healthy') & canon_series(metadata.is_cancer).eq('true')
    exact_malignant = metadata.cell_type.map(lambda cleaned_text: any((canon(input_value.rstrip('*').strip()) in {'malignant cell', 'cancer cell'} for input_value in split_multi(cleaned_text))))
    row_indices = metadata.index[conflict & exact_malignant]
    for row_index in row_indices:
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='confirmed_cell_malignancy', source='explicit cell_type malignant sample', column='disease', old_value='healthy', new_value='unknown', old_code=metadata.at[row_index, 'do_code'], new_code='unknown', action='UNKNOWN', reason='Cancer confirmed by explicit malignant cell type; healthy diagnosis incompatible in this sample context')
    metadata.loc[row_indices, 'disease'] = 'unknown'
    metadata.loc[row_indices, 'do_code'] = 'unknown'
    DIRECT_EVIDENCE_COUNTS['healthy_conflicts_resolved_by_explicit_malignant_cell'] += len(row_indices)
    remaining_rows = canon_series(metadata.disease).eq('healthy') & canon_series(metadata.is_cancer).eq('true')
    metadata.loc[remaining_rows, ['run_accession', 'study_accession', 'biopsy_site', 'biopsy_type', 'organ', 'cell_line', 'cellosaurus_code', 'cell_type', 'cl_code', 'disease', 'do_code', 'is_cancer']].to_csv(OUTPUT_DIR / 'QA_healthy_cancer_unresolved.csv.gz', index=False, compression='gzip')
    DIRECT_EVIDENCE_COUNTS['healthy_cancer_requires_source_evidence'] = int(remaining_rows.sum())

#reconcile direct biological evidence
def reconcile_direct_evidence(metadata, original, uberon, cell_ontology, doid, cell_line_database, audit):
    restore_explicit_cl(metadata, original, cell_ontology, audit)
    restore_direct_organ_from_site(metadata, uberon, audit)
    healthy_cancer_with_explicit_malignant_cell(metadata, audit)
    synchronize_all_ontology_pairs(metadata, audit, uberon, doid, cell_ontology, cell_line_database)
    DIRECT_EVIDENCE_COUNTS['final_unknown_codes'] = sum((int((missing_mask(metadata[annotation_field]) & ~missing_mask(metadata[CODE_FIELD[annotation_field]])).sum()) for annotation_field in CODE_FIELD))
BIOLOGICAL_CORRECTION_COUNTS = Counter()
BIOLOGICAL_REVIEW_NOTES = {}

#read cell line relationships
def parse_hierarchy(cellosaurus_path):
    open_fn = gzip.open if str(cellosaurus_path).endswith('.gz') else open
    identifier = {}
    parent = {}
    accession_value = None
    name = None
    hierarchy_line = None
    taxids = set()

    #store cell line relationship
    def store():
        if accession_value and name and (taxids == {'9606'}):
            identifier.setdefault(canon(name), set()).add(accession_value)
            if hierarchy_line:
                parent[accession_value] = hierarchy_line
    with open_fn(cellosaurus_path, 'rt', encoding='utf-8', errors='replace') as file_handle:
        for raw in file_handle:
            hierarchy_line_text = raw.rstrip('\n')
            if hierarchy_line_text == '//':
                store()
                accession_value = None
                name = None
                hierarchy_line = None
                taxids = set()
            elif hierarchy_line_text.startswith('AC   '):
                accession_value = hierarchy_line_text[5:].strip().split(';')[0]
            elif hierarchy_line_text.startswith('ID   '):
                name = hierarchy_line_text[5:].strip()
            elif hierarchy_line_text.startswith('OX   '):
                taxids.update(re.findall('NCBI_TaxID=(\\d+)', hierarchy_line_text))
            elif hierarchy_line_text.startswith('HI   '):
                pattern_match = re.search('CVCL_[A-Za-z0-9]{4,}', hierarchy_line_text)
                if pattern_match:
                    hierarchy_line = pattern_match.group(0)
        store()
    return (identifier, parent)

#identify unambiguous composite names
def unambiguous_composite(value, cell_line_database):
    full = text(value).rstrip('*').strip()
    atomic = cell_line_database.exact_human_alias(full)
    if atomic:
        return ([full], [atomic])
    terms = split_multi(value)
    if len(terms) == 1:
        original = terms[0].rstrip('*').strip()
        proposed = [input_value.strip() for input_value in re.split('\\s*(?:,|\\band\\b)\\s*', original, flags=re.I) if input_value.strip()]
        if len(proposed) < 2:
            return None
        terms = proposed
    codes = []
    trusted = 0
    for term in terms:
        normalized = term.rstrip('*').strip()
        code = cell_line_database.exact_human_alias(normalized)
        if code:
            codes.append(code)
            trusted += 1
        else:
            ids = cell_line_database.alias_to_accessions.get(canon(normalized), set())
            if ids and (not any((cell_line_database.entries[cell_code].strict_human_for_propagation for cell_code in ids if cell_code in cell_line_database.entries))):
                return None
            codes.append('unknown')
    if trusted < (1 if len(terms) > 1 and ';' in value else 2):
        return None
    return (terms, codes)

#restore cell line identities
def restore_cell_line_identities(metadata, original, cell_line_database, audit, primary_names, parent):
    candidates = original[['cell_line']].drop_duplicates()['cell_line'].tolist()
    reference = {}
    for raw in candidates:
        if not raw or is_missing(raw):
            continue
        answer = unambiguous_composite(raw, cell_line_database)
        if answer:
            component_names = answer[0]
            annotation_code = answer[1]
            reference[raw] = ('; '.join(component_names), join_code_parts(annotation_code))
    old = original.cell_line.map(reference)
    changed = []
    raw_clone_mentions = {}
    raw = find_raw_sra_evidence()
    if raw is not None:
        header = list(pandas.read_csv(raw, nrows=0).columns)
        run_accession_column = next((annotation_code for annotation_code in header if canon(annotation_code) in {'run_accession', 'run', 'accession'}), None)
        sample_evidence_columns = [annotation_code for annotation_code in header if annotation_code != run_accession_column and ('sample' in canon(annotation_code) or 'attribute' in canon(annotation_code)) and any((lookup_key in canon(annotation_code) for lookup_key in ('title', 'description', 'name', 'attribute', 'text', 'context', 'metadata')))]
        potential = original.run_accession[old.notna()].to_list()
        if run_accession_column and sample_evidence_columns:
            valid_runs = set(potential)
            for block in pandas.read_csv(raw, usecols=[run_accession_column] + sample_evidence_columns, dtype=str, keep_default_na=False, chunksize=30000):
                subset = block[block[run_accession_column].isin(valid_runs)]
                for source_record in subset.itertuples(index=False, name=None):
                    raw_clone_mentions[source_record[0]] = ' | '.join((str(annotation_value) for annotation_value in source_record[1:])).casefold()
    BIOLOGICAL_CORRECTION_COUNTS['clone_raw_context_records'] = len(raw_clone_mentions)
    mask = old.notna() & ((old.map(lambda input_value: input_value[1] if isinstance(input_value, tuple) else None) != metadata.cellosaurus_code) | (old.map(lambda input_value: input_value[0] if isinstance(input_value, tuple) else None) != metadata.cell_line))
    for row_index in metadata.index[mask]:
        source_field = original.at[row_index, 'cell_line']
        original_pair = old.at[row_index]
        value = original_pair[0]
        code = original_pair[1]
        current_codes = split_multi(metadata.at[row_index, 'cellosaurus_code'])
        restored_codes = split_multi(code)
        current_names = split_multi(metadata.at[row_index, 'cell_line'])
        meaningful = any((not is_missing(input_value) for input_value in current_names))
        if current_codes == restored_codes and canon(metadata.at[row_index, 'cell_line']) == canon(value):
            continue
        if current_codes == restored_codes and len(current_names) == len(split_multi(value)):
            continue
        if meaningful and current_codes != restored_codes:
            if len(current_codes) == 1 and len(restored_codes) == 1:
                existing = current_codes[0]
                verified = restored_codes[0]
                if parent.get(existing) == verified:
                    clone = cell_line_database.entries.get(existing)
                    raw_sample_text = raw_clone_mentions.get(metadata.at[row_index, 'run_accession'], '')
                    if clone and clone.identifier and (clone.identifier.casefold() in raw_sample_text):
                        BIOLOGICAL_CORRECTION_COUNTS['explicit_raw_clone_preserved'] += 1
                        continue
                if existing != verified and parent.get(existing) != verified:
                    if verified not in primary_names.get(canon(source_field), set()):
                        BIOLOGICAL_CORRECTION_COUNTS['cell_line_conflicting_identity_quarantined'] += 1
                        continue
            elif len(restored_codes) < len(current_codes):
                continue
        old_text = metadata.at[row_index, 'cell_line']
        old_code = metadata.at[row_index, 'cellosaurus_code']
        metadata.at[row_index, 'cell_line'] = value
        metadata.at[row_index, 'cellosaurus_code'] = code
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='cellosaurus_identity', source='Stage1 text + Cellosaurus primary/unique-human-alias + HI', column='cell_line', old_value=old_text, new_value=value, old_code=old_code, new_code=code, action='RESTORE_PROVEN_IDENTITY', reason='Stage1 explicitly identified a different human parent or all members of a composite; never infer a clone from a generic alias')
        changed.append((metadata.at[row_index, 'run_accession'], source_field, old_text, value, old_code, code))
    pandas.DataFrame(changed, columns=['run_accession', 'source_stage1', 'previous_text', 'corrected_text', 'previous_code', 'corrected_code']).to_csv(OUTPUT_DIR / 'QA_cell_line_identity_restorations.csv.gz', index=False, compression='gzip')
    BIOLOGICAL_CORRECTION_COUNTS['cell_line_identity_corrected'] = len(changed)

#restore specific original organs
def restore_specific_stage1_organ(metadata, original, uberon, audit):
    graph = ORGAN_GRAPH['all'] if ORGAN_GRAPH else {}

    #check anatomical ancestry
    def reaches(child, parent):
        if child == parent:
            return True
        queue = [child]
        seen = set()
        for node in queue:
            if node in seen:
                continue
            seen.add(node)
            for parent_code in graph.get(node, []):
                if parent_code == parent:
                    return True
                if parent_code not in seen and len(seen) < 250:
                    queue.append(parent_code)
        return False
    transform = {}
    src_pairs = original[['organ', 'organ_uberon_code']].drop_duplicates()
    for field_value, code in src_pairs.itertuples(index=False, name=None):
        names = split_multi(field_value)
        codes = split_multi(code)
        if not names or any((is_missing(organ_label) for organ_label in names)):
            continue
        if any((species_incompatible('organ', organ_label, codes[row_index] if row_index < len(codes) else 'unknown') for row_index, organ_label in enumerate(names))):
            continue
        acceptable = True
        for component_index, name in enumerate(names):
            clear = name.rstrip('*').strip()
            official = uberon.exact_code(clear)
            candidate = uberon.valid_code(codes[component_index]) if component_index < len(codes) else None
            if not official and (not (candidate and canon(uberon.label(candidate) or '') == canon(clear))):
                acceptable = False
                break
            if official and candidate and (official != candidate):
                pass
        if not acceptable:
            continue
        repaired = repair_one_pair(field_value, code, uberon)
        transform[field_value, code] = (field_value, repaired)
    candidates = []
    for row_index in metadata.index[~missing_mask(original.organ)]:
        previous = original.at[row_index, 'organ']
        prev_code = original.at[row_index, 'organ_uberon_code']
        now = metadata.at[row_index, 'organ']
        now_code = metadata.at[row_index, 'organ_uberon_code']
        repaired_organ_pair = transform.get((previous, prev_code))
        if not repaired_organ_pair:
            continue
        previous_names = split_multi(previous)
        previous_codes = split_multi(repaired_organ_pair[1])
        updated_codes = split_multi(now_code)
        desired = False
        if is_missing(now):
            desired = True
        elif len(previous_names) == 1 and len(previous_codes) == 1 and (len(updated_codes) == 1) and (not is_missing(previous_codes[0])) and (not is_missing(updated_codes[0])):
            if previous_codes[0] != updated_codes[0] and reaches(previous_codes[0], updated_codes[0]):
                desired = True
        if not desired:
            continue
        if not is_missing(now) and len(previous_codes) != len(updated_codes):
            continue
        candidates.append((row_index, previous, repaired_organ_pair[1]))
    for row_index, field_value, code in candidates:
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='stage1_anatomy_preservation', source='explicit Stage1 + UBERON is_a/part_of', column='organ', old_value=metadata.at[row_index, 'organ'], new_value=field_value, old_code=metadata.at[row_index, 'organ_uberon_code'], new_code=code, action='RESTORE_SPECIFIC_ORIGINAL', reason='Protect recorded specific human anatomy against unknown or broader category')
        metadata.at[row_index, 'organ'] = field_value
        metadata.at[row_index, 'organ_uberon_code'] = code
    BIOLOGICAL_CORRECTION_COUNTS['organ_explicit_stage1_restored'] = len(candidates)

#restore original cell types
def recover_stage1_cell_types(metadata, original, cell_ontology, audit):
    candidates = missing_mask(metadata.cell_type) & ~missing_mask(original.cell_type)
    dictionary = {}
    for field_value in original.loc[candidates, 'cell_type'].unique():
        names = split_multi(field_value)
        if not names or any((species_incompatible('cell_type', cell_type_name) for cell_type_name in names)):
            continue
        code = []
        okay = True
        for name in names:
            term = name.rstrip('*').strip()
            hit = cell_ontology.exact_code(term)
            if hit and hit not in ONTOLOGY_ROOTS and cell_ontology.valid_code(hit):
                code.append(hit)
            elif re.fullmatch('[A-Za-z][A-Za-z\\- ]{2,65}\\s+(?:cells?|fibers?)', term, re.I) and (not re.search('\\b(?:cell line|tumor|cancer|unknown|culture|assay|collection)\\b', term, re.I)):
                code.append('unknown')
            else:
                okay = False
                break
        if okay:
            dictionary[field_value] = join_code_parts(code)
    mask = candidates & original.cell_type.isin(dictionary)
    for field_value, code in dictionary.items():
        row_indices = metadata.index[mask & original.cell_type.eq(field_value)]
        if not len(row_indices):
            continue
        for row_index in row_indices:
            audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='recover_cell_type', source='explicit Stage1 + human CL where possible', column='cell_type', old_value=metadata.at[row_index, 'cell_type'], new_value=field_value, old_code=metadata.at[row_index, 'cl_code'], new_code=code, action='RECOVER_SOURCE_INFORMATION', reason='Explicit cell descriptor retained; code unknown is preferable to deleting the cell identity')
        metadata.loc[row_indices, 'cell_type'] = field_value
        metadata.loc[row_indices, 'cl_code'] = code
        BIOLOGICAL_CORRECTION_COUNTS['cell_type_from_stage1_restored'] += len(row_indices)

#refine organ using cell line
def refine_coarse_organ_from_confirmed_cell_line(metadata, cell_line_database, uberon, audit):
    graph = ORGAN_GRAPH['all'] if ORGAN_GRAPH else {}

    #check anatomical ancestry
    def reaches(child, parent):
        if child == parent:
            return True
        seen = set()
        queue = [child]
        for current_term in queue:
            if current_term in seen:
                continue
            seen.add(current_term)
            for parent_code in graph.get(current_term, []):
                if parent_code == parent:
                    return True
                if parent_code not in seen and len(seen) < 350:
                    queue.append(parent_code)
        return False
    candidate = ~missing_mask(metadata.organ) & ~missing_mask(metadata.cellosaurus_code) & ~missing_mask(metadata.biopsy_site) & ~canon_series(metadata.biopsy_type).eq('metastasis')
    rows = metadata.loc[candidate, ['biopsy_site', 'bs_uberon_code', 'organ', 'organ_uberon_code', 'cellosaurus_code']].drop_duplicates()
    mapping = {}
    for biopsy, biopsy_code_string, organ, organ_code_string, cellosaurus_accessions_string in rows.itertuples(index=False, name=None):
        cell_accession_value = split_multi(cellosaurus_accessions_string)
        if len(cell_accession_value) != 1 or cell_accession_value[0] not in cell_line_database.entries:
            continue
        item = cell_line_database.entries[cell_accession_value[0]]
        if item.taxids != {'9606'} or len(item.sites) != 1:
            continue
        reference_site = item.sites[0]
        site_label = reference_site[0]
        site_code = reference_site[1]
        if not uberon.valid_code(site_code) or not uberon.label(site_code):
            continue
        if is_anatomically_nonhuman(site_label, site_code):
            continue
        current_codes = split_multi(organ_code_string)
        if len(current_codes) != 1 or is_missing(current_codes[0]) or current_codes[0] == site_code:
            continue
        if not reaches(site_code, current_codes[0]):
            continue
        biopsy_site_codes = split_multi(biopsy_code_string)
        if not any((not is_missing(input_value) and reaches(input_value, site_code) for input_value in biopsy_site_codes)):
            continue
        mapping[biopsy, biopsy_code_string, organ, organ_code_string, cellosaurus_accessions_string] = (uberon.label(site_code), site_code)
    refined_count = 0
    for (biopsy, biopsy_code_string, organ, organ_code_string, cellosaurus_accessions_string), (value, code) in mapping.items():
        mask = candidate & metadata.biopsy_site.eq(biopsy) & metadata.bs_uberon_code.eq(biopsy_code_string) & metadata.organ.eq(organ) & metadata.organ_uberon_code.eq(organ_code_string) & metadata.cellosaurus_code.eq(cellosaurus_accessions_string)
        for row_index in metadata.index[mask]:
            audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='cvcl_anatomic_refinement', source='independent Cellosaurus derived-from-site + sampled biopsy UBERON + hierarchy', column='organ', old_value=organ, new_value=value, old_code=organ_code_string, new_code=code, action='RECOVER_GRANULARITY', reason='The specific cultured-cell origin is supported by both Cellosaurus and the biopsy structure; no primary-tumour inference')
        metadata.loc[mask, 'organ'] = value
        metadata.loc[mask, 'organ_uberon_code'] = code
        refined_count += int(mask.sum())
    BIOLOGICAL_CORRECTION_COUNTS['organ_cellosaurus_specifically_refined'] = refined_count

#count unresolved metastatic origins
def infer_metastatic_biopsy_organ(metadata, uberon, audit):
    metastatic = canon_series(metadata.biopsy_type).isin({'metastasis', 'metastatic', 'metastasizing', 'meta'})
    pending = metastatic & missing_mask(metadata.organ) & ~missing_mask(metadata.biopsy_site)
    column_names = ['run_accession', 'study_accession', 'biopsy_type', 'biopsy_site', 'bs_uberon_code', 'organ', 'organ_uberon_code', 'disease', 'cell_line', 'cellosaurus_code']
    metadata.loc[pending, column_names].to_csv(OUTPUT_DIR / 'QA_metastasis_primary_organ_unresolved.csv.gz', index=False, compression='gzip')
    BIOLOGICAL_CORRECTION_COUNTS['metastatic_site_to_organ_inferred'] = 0
    BIOLOGICAL_CORRECTION_COUNTS['metastatic_primary_origin_unresolved'] = int(pending.sum())

#reconcile disease and malignancy
def fix_cancer_and_healthy(metadata, cell_line_database, audit):
    malign = metadata.cell_type.map(lambda input_value: any((canon(component_value.rstrip('*').strip()) in {'malignant cell', 'cancer cell'} for component_value in split_multi(input_value))))
    contrad = malign & canon_series(metadata.is_cancer).eq('false')
    for row_index in metadata.index[contrad]:
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='explicit_malignancy', source='explicit malignant cell identity', column='is_cancer', old_value='false', new_value='true', action='BIOLOGICAL_CONSISTENCY', reason='Direct malignant sample annotation incompatible with is_cancer=false')
    metadata.loc[contrad, 'is_cancer'] = 'true'
    BIOLOGICAL_CORRECTION_COUNTS['explicit_malignant_cell_false_to_true'] = int(contrad.sum())
    conflict = canon_series(metadata.disease).eq('healthy') & canon_series(metadata.is_cancer).eq('true')
    for row_index in metadata.index[conflict]:
        code = metadata.at[row_index, 'cellosaurus_code']
        categories = [cell_line_database.entries[component_text].category for component_text in split_multi(code) if component_text in cell_line_database.entries]
        evidence = 'direct malignant cell' if bool(malign.at[row_index]) else 'Cellosaurus confirmed cancer' if any((canon(annotation_code) == 'cancer cell line' for annotation_code in categories)) else 'is_cancer=true only; unresolved direction of original conflict'
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='healthy_cancer_reconciliation', source=evidence, column='disease', old_value='healthy', new_value='unknown', old_code=metadata.at[row_index, 'do_code'], new_code='unknown', action='UNKNOWN', reason='Enforce non-contradiction without inventing disease or reversing unverified cancer status')
    metadata.loc[conflict, 'disease'] = 'unknown'
    metadata.loc[conflict, 'do_code'] = 'unknown'
    BIOLOGICAL_CORRECTION_COUNTS['healthy_true_disease_to_unknown'] = int(conflict.sum())
    BIOLOGICAL_CORRECTION_COUNTS['remaining_healthy_true'] = int((canon_series(metadata.disease).eq('healthy') & canon_series(metadata.is_cancer).eq('true')).sum())
    metadata.loc[conflict, ['run_accession', 'study_accession', 'biopsy_site', 'biopsy_type', 'cell_line', 'cellosaurus_code', 'cell_type', 'organ', 'disease', 'is_cancer']].to_csv(OUTPUT_DIR / 'QA_resolved_healthy_cancer.csv.gz', index=False, compression='gzip')

#audit biological consistency
def biological_QA(metadata, original, cell_line_database, uberon, cell_ontology, doid):
    pairs = {('biopsy_site', 'bs_uberon_code'): uberon, ('organ', 'organ_uberon_code'): uberon, ('cell_type', 'cl_code'): cell_ontology, ('disease', 'do_code'): doid, ('cell_line', 'cellosaurus_code'): cell_line_database}
    mismatch = []
    semantic = []
    for (field, ontology_field_name), biological_reference in pairs.items():
        sampled = metadata[[field, ontology_field_name]].drop_duplicates()
        for field_value, paired_code_text in sampled.itertuples(index=False, name=None):
            names = cell_line_components(field_value, cell_line_database) if field == 'cell_line' else split_multi(field_value)
            codes = split_multi(paired_code_text)
            if is_missing(field_value):
                continue
            if len(names) != len(codes):
                mismatch.append((field, field_value, paired_code_text, 'component_count'))
                continue
            for name, code in zip(names, codes):
                if is_missing(name) and (not is_missing(code)):
                    mismatch.append((field, field_value, paired_code_text, 'orphan_component'))
                if is_missing(code) or is_missing(name):
                    continue
                actual = biological_reference.exact_human_alias(name) if field == 'cell_line' else biological_reference.exact_code(name.rstrip('*').strip())
                if actual and actual != code:
                    semantic.append((field, name, code, actual, field_value, paired_code_text))
    pandas.DataFrame(mismatch, columns=['field', 'value', 'code', 'reason']).to_csv(OUTPUT_DIR / 'QA_corrected_code_structural_mismatches.csv', index=False)
    pandas.DataFrame(semantic, columns=['field', 'component', 'assigned_code', 'ontology_exact_code', 'whole_value', 'whole_codes']).to_csv(OUTPUT_DIR / 'QA_exact_ontology_code_conflicts.csv', index=False)
    BIOLOGICAL_CORRECTION_COUNTS['ontology_structural_conflicts_unique_pairs'] = len(mismatch)
    BIOLOGICAL_CORRECTION_COUNTS['ontology_exact_mismatch_unique_components'] = len(semantic)
    BIOLOGICAL_CORRECTION_COUNTS['final_healthy_true'] = int((canon_series(metadata.disease).eq('healthy') & canon_series(metadata.is_cancer).eq('true')).sum())
    BIOLOGICAL_CORRECTION_COUNTS['final_malignant_cell_false'] = int((metadata.cell_type.map(lambda input_value: any((canon(component_value) in {'malignant cell', 'cancer cell'} for component_value in split_multi(input_value)))) & metadata.is_cancer.eq('false')).sum())
    summary = []
    for field in ('biopsy_site', 'organ', 'cell_type', 'cell_line', 'disease'):
        missing_after = missing_mask(metadata[field])
        source_nonmissing = ~missing_mask(original[field])
        count = int((missing_after & source_nonmissing).sum())
        summary.append((field, count))
    pandas.DataFrame(summary, columns=['field', 'stage1_informative_to_final_missing']).to_csv(OUTPUT_DIR / 'QA_coverage_loss_summary.csv', index=False)
    BIOLOGICAL_REVIEW_NOTES['stage1_loss_counts'] = dict(summary)
PRIMARY_NAMES = {}
PARENTS = {}

#reconcile detailed biological annotations
def reconcile_biological_annotations(metadata, original, uberon, cell_ontology, doid, cell_line_database, audit):
    global PRIMARY_NAMES, PARENTS
    cell_line_hierarchy = parse_hierarchy(CELLOSAURUS)
    PRIMARY_NAMES = cell_line_hierarchy[0]
    parents = cell_line_hierarchy[1]
    PARENTS = parents
    restore_cell_line_identities(metadata, original, cell_line_database, audit, PRIMARY_NAMES, parents)
    restore_specific_stage1_organ(metadata, original, uberon, audit)
    refine_coarse_organ_from_confirmed_cell_line(metadata, cell_line_database, uberon, audit)
    recover_stage1_cell_types(metadata, original, cell_ontology, audit)
    infer_metastatic_biopsy_organ(metadata, uberon, audit)
    fix_cancer_and_healthy(metadata, cell_line_database, audit)
    synchronize_all_ontology_pairs(metadata, audit, uberon, doid, cell_ontology, cell_line_database)
    biological_QA(metadata, original, cell_line_database, uberon, cell_ontology, doid)
    print('[NORMALIZATION] Biological correction counts:', dict(BIOLOGICAL_CORRECTION_COUNTS), flush=True)

#record failed publication checks
def write_all_failing_checks(validation):
    failed = {lookup_key: annotation_value for lookup_key, annotation_value in validation.items() if isinstance(annotation_value, int) and annotation_value != 0 and (lookup_key not in ('input_runs', 'output_runs'))}
    obj = {'publication_gate': validation.get('publication_gate'), 'failed_checks': failed, 'blockers': validation.get('blockers', []), 'warnings': validation.get('warnings', []), 'biological_correction_counts': dict(BIOLOGICAL_CORRECTION_COUNTS), 'provenance': BIOLOGICAL_REVIEW_NOTES, 'final_identity_counts': dict(FINAL_IDENTITY_COUNTS), 'direct_evidence_counts': dict(DIRECT_EVIDENCE_COUNTS), 'reference_checks': dict(REFERENCE_CHECK_COUNTS)}
    path = OUTPUT_DIR / 'FINAL_all_failures.json'
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf8')
    print('\n' + '=' * 79 + '\nPUBLICATION CHECKS\n' + '=' * 79, flush=True)
    for lookup_key, annotation_value in sorted(failed.items()):
        print('FAIL:', lookup_key, '=', annotation_value, flush=True)
    for validation_message in obj['blockers']:
        print('BLOCKER:', validation_message, flush=True)
    for validation_message in obj['warnings']:
        print('WARNING:', validation_message, flush=True)
    print('Full audit:', path, flush=True)
FINAL_IDENTITY_COUNTS = Counter()
RISKY_GENERIC = {'wt', 'w.t.', 'wild type', 'wild-type', 'wildtype', 'ko', 'knockout', 'knock-out', 'kd', 'knockdown', 'control', 'ctrl', 'mock', 'mock treated', 'untreated', 'vehicle', 'normal', 'healthy', 'parental', 'sample', 'wild type cells', 'wild-type cells', 'non-treated', 'negative control', 'positive control'}

#detect uninformative cell names
def low_information_cell_line_name(name):
    lookup_key = canon(text(name).strip().rstrip('*').strip())
    return lookup_key in RISKY_GENERIC or bool(re.fullmatch('[+\\-]{1,2}/[+\\-]{1,2}(?:\\s*\\([a-z]\\))?', lookup_key))

#verify final cell line identities
def final_cellosaurus_identity(metadata, cell_line_database, audit):
    pairs = metadata[['cell_line', 'cellosaurus_code']].drop_duplicates()
    text_changes = {}
    code_changes = {}
    reasons = {}
    findings = []
    #verify each distinct name and accession
    for name, prior_code in pairs.itertuples(index=False, name=None):
        previous_components = cell_line_components(name, cell_line_database)
        if is_missing(name) or canon(name) == 'primary tissue':
            updated_name = name
            updated_code = 'unknown'
            reason = 'missing_or_primary_tissue'
        elif len(previous_components) == 1 and low_information_cell_line_name(previous_components[0]) and (not cell_line_database.exact_human_alias(previous_components[0])):
            updated_name = 'unknown'
            updated_code = 'unknown'
            reason = 'genotype_or_status_not_cell_line_identity'
        else:
            updated_name = name
            updated_codes = []
            prior_accessions = split_multi(prior_code)
            for component_index, part in enumerate(previous_components):
                if is_missing(part) or (low_information_cell_line_name(part) and (not cell_line_database.exact_human_alias(part))):
                    updated_codes.append('unknown')
                    continue
                certain = cell_line_database.exact_human_alias(part)
                prior = prior_accessions[component_index] if len(prior_accessions) == len(previous_components) else 'unknown'
                validprior = cell_line_database.human_code(prior)
                if certain:
                    updated_codes.append(certain)
                elif validprior and canon(part.rstrip('*').strip()) in {canon(cell_line_database.entries[validprior].identifier), *(canon(component_text) for component_text in cell_line_database.entries[validprior].synonyms)} and (not low_information_cell_line_name(part)):
                    aliases = cell_line_database.alias_to_accessions.get(canon(part.rstrip('*').strip()), set())
                    updated_codes.append(validprior if aliases == {validprior} else 'unknown')
                else:
                    updated_codes.append('unknown')
            updated_code = join_code_parts(updated_codes)
            reason = 'anchored_human_name_and_positional_codes'
        key = name + '\x1e' + prior_code
        if updated_name != name or updated_code != prior_code:
            text_changes[key] = updated_name
            code_changes[key] = updated_code
            reasons[key] = reason
            findings.append((name, prior_code, updated_name, updated_code, reason))
    keys = metadata.cell_line + '\x1e' + metadata.cellosaurus_code
    mask = keys.isin(text_changes)
    if mask.any():
        before = metadata.loc[mask, ['run_accession', 'cell_line', 'cellosaurus_code', 'is_cancer', 'disease']].copy()
        before['new_cell_line'] = keys[mask].map(text_changes).values
        before['new_cellosaurus_code'] = keys[mask].map(code_changes).values
        before['reason'] = keys[mask].map(reasons).values
        before.to_csv(OUTPUT_DIR / 'QA_CVCL_identity_corrections.csv.gz', index=False, compression='gzip')
        #record each corrected cell identity
        for row_index in metadata.index[mask]:
            lookup_key = keys.at[row_index]
            audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='cell_line_identity', source='Cellosaurus preferred human names + globally unique aliases', column='cell_line', old_value=metadata.at[row_index, 'cell_line'], new_value=text_changes[lookup_key], old_code=metadata.at[row_index, 'cellosaurus_code'], new_code=code_changes[lookup_key], action='REVALIDATE_IDENTITY', reason=reasons[lookup_key])
        metadata.loc[mask, 'cell_line'] = keys[mask].map(text_changes)
        metadata.loc[mask, 'cellosaurus_code'] = keys[mask].map(code_changes)
    else:
        pandas.DataFrame(columns=['run_accession', 'cell_line', 'cellosaurus_code', 'is_cancer', 'disease', 'new_cell_line', 'new_cellosaurus_code', 'reason']).to_csv(OUTPUT_DIR / 'QA_CVCL_identity_corrections.csv.gz', index=False, compression='gzip')
    pandas.DataFrame(findings, columns=['old_name', 'old_code', 'new_name', 'new_code', 'reason']).to_csv(OUTPUT_DIR / 'QA_unique_cell_line_decisions.csv', index=False)
    FINAL_IDENTITY_COUNTS['cvcl_identity_corrected_runs'] = int(mask.sum())
    FINAL_IDENTITY_COUNTS['cvcl_identity_corrected_unique_pairs'] = len(findings)

#verify final malignancy status
def final_malignancy_consistency(metadata, cell_line_database, audit):
    cancer = {cell_accession for cell_accession, cell_entry in cell_line_database.entries.items() if cell_entry.strict_human_for_propagation and canon(cell_entry.category) == 'cancer cell line'}
    unique = metadata.cellosaurus_code.drop_duplicates().tolist()
    lookup = {annotation_value: any((cell_code in cancer for cell_code in split_multi(annotation_value))) for annotation_value in unique}
    confirmed = metadata.cellosaurus_code.map(lookup)
    require = confirmed & metadata.is_cancer.eq('false')
    metadata.loc[require, ['run_accession', 'cell_line', 'cellosaurus_code', 'disease', 'is_cancer']].to_csv(OUTPUT_DIR / 'QA_confirmed_cancer_false_before.csv.gz', index=False, compression='gzip')
    for row_index in metadata.index[require]:
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='confirmed_cancer_status', source='Strictly human, positively identified Cellosaurus CA=Cancer cell line', column='is_cancer', old_value='false', new_value='true', action='BIOLOGICAL_CONSISTENCY', reason='Confirmed sample cell-line identity is cancer, after generic alias rejection')
    metadata.loc[require, 'is_cancer'] = 'true'
    FINAL_IDENTITY_COUNTS['confirmed_cancer_false_to_true'] = int(require.sum())
    contradiction = canon_series(metadata.disease).eq('healthy') & metadata.is_cancer.eq('true')
    for row_index in metadata.index[contradiction]:
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='healthy_cancer_noncontradiction', source='User-defined coherence policy', column='disease', old_value=metadata.at[row_index, 'disease'], new_value='unknown', old_code=metadata.at[row_index, 'do_code'], new_code='unknown', action='UNKNOWN', reason='Never publish healthy with cancer=true; no unsupported new diagnosis')
    metadata.loc[contradiction, 'disease'] = 'unknown'
    metadata.loc[contradiction, 'do_code'] = 'unknown'
    FINAL_IDENTITY_COUNTS['final_healthy_cancer_resolved'] = int(contradiction.sum())
    FINAL_IDENTITY_COUNTS['confirmed_cancer_false_remaining'] = int((confirmed & metadata.is_cancer.eq('false')).sum())

#check parent and clone evidence
def parent_clone_raw_evidence(metadata, cell_line_database, audit):
    parents = PARENTS
    eligible = {child: parent_code for child, parent_code in parents.items() if child in cell_line_database.entries and parent_code in cell_line_database.entries and cell_line_database.entries[child].strict_human_for_propagation and cell_line_database.entries[parent_code].strict_human_for_propagation}
    has_single_known_parent = metadata.cellosaurus_code.map(lambda input_value: bool(input_value and ';' not in input_value and (input_value in eligible)))
    if not has_single_known_parent.any():
        pandas.DataFrame(columns=['run_accession', 'cell_line', 'cellosaurus_code', 'parent_code', 'parent_name', 'raw_sample_context_found', 'evidence_class']).to_csv(OUTPUT_DIR / 'QA_parent_clone_evidence.csv.gz', index=False, compression='gzip')
        return
    selected_references = metadata.loc[has_single_known_parent, ['run_accession', 'cell_line', 'cellosaurus_code']].copy()
    selected_references['parent_code'] = selected_references.cellosaurus_code.map(eligible)
    selected_references['parent_name'] = selected_references.parent_code.map(lambda parent_accession: cell_line_database.entries[parent_accession].identifier)
    raw = find_raw_sra_evidence()
    texts = {}
    if raw is not None:
        header = list(pandas.read_csv(raw, nrows=0).columns)
        accession = next((column_label for column_label in header if canon(column_label) in {'run_accession', 'run', 'accession'}), None)
        fields = [column_label for column_label in header if column_label != accession and (('sample' in canon(column_label) or 'attribute' in canon(column_label)) and any((evidence_keyword in canon(column_label) for evidence_keyword in ('title', 'description', 'name', 'attribute', 'text', 'context', 'metadata'))))]
        if accession and fields:
            wanted = set(selected_references.run_accession)
            for chunk in pandas.read_csv(raw, usecols=[accession] + fields, dtype=str, keep_default_na=False, chunksize=30000):
                for source_record in chunk.loc[chunk[accession].isin(wanted), [accession] + fields].itertuples(index=False, name=None):
                    texts[source_record[0]] = ' | '.join((str(raw_field_value) for raw_field_value in source_record[1:])).casefold()

    #find exact label in evidence
    def exact_label(label, raw_sample_text):
        if not label or not raw_sample_text:
            return False
        expression = '(?<![a-z0-9])' + re.escape(label.casefold()) + '(?![a-z0-9])'
        return bool(re.search(expression, raw_sample_text))
    decisions = []
    corrections = []
    for row_index in metadata.index[has_single_known_parent]:
        cell_line_code = metadata.at[row_index, 'cellosaurus_code']
        clone_entry = cell_line_database.entries[cell_line_code]
        parent = cell_line_database.entries[eligible[cell_line_code]]
        sample_evidence = texts.get(metadata.at[row_index, 'run_accession'], '')
        if exact_label(clone_entry.identifier, sample_evidence):
            status = 'EXPLICIT_CLONE_RAW_PRESERVED'
        elif exact_label(parent.identifier, sample_evidence):
            status = 'EXPLICIT_PARENT_RAW_RESTORED'
            corrections.append((row_index, parent.identifier, parent.accession))
        else:
            status = 'CLONE_UNCONFIRMED_IN_AVAILABLE_SAMPLE_RAW'
        decisions.append((metadata.at[row_index, 'run_accession'], metadata.at[row_index, 'cell_line'], cell_line_code, parent.accession, parent.identifier, bool(sample_evidence), status))
    for row_index, name, code in corrections:
        old = metadata.at[row_index, 'cell_line']
        prior_code = metadata.at[row_index, 'cellosaurus_code']
        audit.write(run_accession=metadata.at[row_index, 'run_accession'], stage='parent_clone_raw', source='run-specific sample RAW + Cellosaurus HI', column='cell_line', old_value=old, new_value=name, old_code=prior_code, new_code=code, action='RESTORE_PARENTAL_LINE', reason='Sample RAW explicitly identifies parent, not clone')
        metadata.at[row_index, 'cell_line'] = name
        metadata.at[row_index, 'cellosaurus_code'] = code
    pandas.DataFrame(decisions, columns=['run_accession', 'cell_line', 'cellosaurus_code', 'parent_code', 'parent_name', 'raw_sample_context_found', 'evidence_class']).to_csv(OUTPUT_DIR / 'QA_parent_clone_evidence.csv.gz', index=False, compression='gzip')
    FINAL_IDENTITY_COUNTS['parent_clone_candidates'] = len(decisions)
    FINAL_IDENTITY_COUNTS['parent_explicitly_restored_from_sample_raw'] = len(corrections)
    FINAL_IDENTITY_COUNTS['clones_with_raw_explicit_evidence'] = sum((input_value[-1] == 'EXPLICIT_CLONE_RAW_PRESERVED' for input_value in decisions))
    FINAL_IDENTITY_COUNTS['clones_without_decisive_raw_evidence'] = sum((input_value[-1] == 'CLONE_UNCONFIRMED_IN_AVAILABLE_SAMPLE_RAW' for input_value in decisions))

#reconcile identity and malignancy
def reconcile_identity_and_malignancy(metadata, original, cell_line_database, uberon, cell_ontology, doid, audit):
    parent_clone_raw_evidence(metadata, cell_line_database, audit)
    final_cellosaurus_identity(metadata, cell_line_database, audit)
    final_malignancy_consistency(metadata, cell_line_database, audit)
    synchronize_all_ontology_pairs(metadata, audit, uberon, doid, cell_ontology, cell_line_database)
    biological_QA(metadata, original, cell_line_database, uberon, cell_ontology, doid)
    print('[NORMALIZATION] Final verified correction counts:', dict(FINAL_IDENTITY_COUNTS), flush=True)

#complete final publication checks
def additional_publication_checks(metadata, cellosaurus):
    checks = {}
    for annotation_text_column, ontology_code_column in CODE_FIELD.items():
        missing = missing_mask(metadata[annotation_text_column])
        coded = ~missing_mask(metadata[ontology_code_column])
        checks['orphan_' + ontology_code_column] = int((missing & coded).sum())
    codes = ['bs_uberon_code', 'organ_uberon_code', 'cl_code', 'do_code']
    checks['ontology_root_code_rows'] = sum((int(metadata[annotation_code].map(lambda input_value: any((component_value in ONTOLOGY_ROOTS for component_value in split_multi(input_value)))).sum()) for annotation_code in codes))
    checks['nonhuman_uberon_code_rows'] = sum((int(metadata[annotation_code].map(lambda input_value: any((is_anatomically_nonhuman('', component_value) for component_value in split_multi(input_value)))).sum()) for annotation_code in ('bs_uberon_code', 'organ_uberon_code')))
    require = metadata.treatment.str.strip().str.casefold().isin(MISSING_VALUES | {'untreated', 'without treatment', 'no treatment', 'not treated', 'not applicable'})
    checks['treatment_unknown_time_not_applicable_missing'] = int((require & metadata.treatment_time.ne('not applicable')).sum())
    checks['treatment_unknown_response_not_applicable_missing'] = int((require & metadata.response.ne('not applicable')).sum())
    checks['ancillary_not_applicable_count_delta'] = abs(int(metadata.treatment_time.eq('not applicable').sum()) - int(metadata.response.eq('not applicable').sum()))
    ca_cancer = {entry_key for entry_key, cell_entry in cellosaurus.entries.items() if cell_entry.strict_human_for_propagation and canon(cell_entry.category) == 'cancer cell line'}
    checks['confirmed_cancer_CVCL_false'] = int((metadata.cellosaurus_code.map(lambda input_value: bool(split_multi(input_value)) and all((component_value in ca_cancer for component_value in split_multi(input_value)))) & metadata.is_cancer.eq('false')).sum())
    checks['unresolved_manual_conflicts'] = sum(('Conflicting informative manual' in publication_blocker for publication_blocker in BLOCKERS))
    checks['known_nonhuman_cell_line_label_rows'] = int(REFERENCE_CHECK_COUNTS.get('nonhuman_cell_line_names_runs', 0))
    checks['raw_nonhuman_or_mixed_sample_taxon_rows'] = int(REFERENCE_CHECK_COUNTS.get('raw_sample_nonhuman_or_mixed_rows', 0))
    checks['raw_taxon_provenance_unverifiable'] = int(REFERENCE_CHECK_COUNTS.get('raw_sample_taxon_unverifiable', 0))
    checks['healthy_disease_cancer_true_unresolved'] = int((canon_series(metadata.disease).eq('healthy') & canon_series(metadata.is_cancer).eq('true')).sum())
    checks.pop('known_nonhuman_cell_line_label_rows', None)
    checks['raw_nonhuman_or_mixed_sample_taxon_rows'] = int(DIRECT_EVIDENCE_COUNTS.get('run_taxon_nonhuman_or_conflicting', 0))
    checks['raw_sample_taxon_rows_unverified'] = int(DIRECT_EVIDENCE_COUNTS.get('run_taxon_unverified', len(metadata)))
    checks['unresolved_healthy_sample_cancer_context'] = int(DIRECT_EVIDENCE_COUNTS.get('healthy_cancer_requires_source_evidence', 0))
    checks['orphan_code_rows'] = int(DIRECT_EVIDENCE_COUNTS.get('final_unknown_codes', 0))
    checks['unresolved_healthy_sample_cancer_context'] = int(BIOLOGICAL_CORRECTION_COUNTS['final_healthy_true'])
    checks['biological_healthy_true_remaining'] = int(BIOLOGICAL_CORRECTION_COUNTS['final_healthy_true'])
    checks['malignant_cell_false_remaining'] = int(BIOLOGICAL_CORRECTION_COUNTS['final_malignant_cell_false'])
    checks['composite_orphan_conflicts'] = int(BIOLOGICAL_CORRECTION_COUNTS['ontology_structural_conflicts_unique_pairs'])
    checks['ontology_exact_code_mismatch'] = int(BIOLOGICAL_CORRECTION_COUNTS['ontology_exact_mismatch_unique_components'])
    for key in ('raw_taxon_provenance_unverifiable', 'raw_sample_taxon_rows_unverified', 'raw_nonhuman_or_mixed_sample_taxon_rows'):
        checks.pop(key, None)
    checks['unresolved_healthy_sample_cancer_context'] = int((canon_series(metadata.disease).eq('healthy') & canon_series(metadata.is_cancer).eq('true')).sum())
    entries = cellosaurus.entries
    strict_ids = {entry_key for entry_key, annotation_value in entries.items() if annotation_value.strict_human_for_propagation}
    present = metadata.cellosaurus_code.drop_duplicates()
    illegal = {code_parts_value for raw in present for code_parts_value in split_multi(raw) if not is_missing(code_parts_value) and code_parts_value not in strict_ids}
    checks['nonhuman_cellosaurus_code_distinct'] = len(illegal)
    if illegal:
        (OUTPUT_DIR / 'QA_disallowed_foreign_CVCL_ids.txt').write_text('\n'.join(sorted(illegal)))
    checks['metastatic_site_inference_count'] = int(BIOLOGICAL_CORRECTION_COUNTS.get('metastatic_site_to_organ_inferred', 0))
    checks['confirmed_cancer_false_remaining'] = int(FINAL_IDENTITY_COUNTS['confirmed_cancer_false_remaining'])
    checks['final_healthy_true_remaining'] = int((canon_series(metadata.disease).eq('healthy') & metadata.is_cancer.eq('true')).sum())
    return checks

#apply semi-manual normalization
def apply_manual_normalization(arguments_given):
    global RESULTS_ROOT, OUTPUT_DIR, OUTPUT_FINAL, OUTPUT_FAILED, MANUAL_DIR, REFERENCE_DIR
    global CELLOSAURUS, CL_OBO, DOID_OBO, DOID_OWL, NCBITAXON_OBO, UBERON_HUMAN, UBERON_BASIC, UBERON_OWL
    RESULTS_ROOT = arguments_given.work_dir / 'bond'
    OUTPUT_DIR = RESULTS_ROOT.parent / 'manual'
    OUTPUT_FINAL = OUTPUT_DIR / 'normalized_metadata.csv.gz'
    OUTPUT_FAILED = OUTPUT_DIR / 'failed_validation_metadata.csv.gz'
    MANUAL_DIR = arguments_given.manual_dir
    REFERENCE_DIR = arguments_given.reference_dir
    CELLOSAURUS = REFERENCE_DIR / 'cellosaurus.txt'
    CL_OBO = REFERENCE_DIR / 'cl.obo'
    DOID_OBO = REFERENCE_DIR / 'doid.obo'
    DOID_OWL = REFERENCE_DIR / 'doid.owl'
    NCBITAXON_OBO = REFERENCE_DIR / 'ncbitaxon.obo'
    UBERON_HUMAN = REFERENCE_DIR / 'uberon-human-view.obo'
    UBERON_BASIC = REFERENCE_DIR / 'uberon-basic.obo'
    UBERON_OWL = REFERENCE_DIR / 'uberon.owl'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage1 = RESULTS_ROOT / 'stage1_normalized_metadata.csv.gz'
    required = [stage1, CELLOSAURUS, CL_OBO, DOID_OBO, NCBITAXON_OBO, UBERON_HUMAN, UBERON_BASIC]
    for reference_path in required:
        if not reference_path.exists():
            raise FileNotFoundError(reference_path)
    if not MANUAL_DIR.exists():
        raise FileNotFoundError(MANUAL_DIR)
    audit_manual = AuditWriter(OUTPUT_DIR / 'AUDIT_manual_dictionary_changes.csv.gz')
    audit_reassign = AuditWriter(OUTPUT_DIR / 'AUDIT_column_reassignments.csv.gz')
    audit_ontology = AuditWriter(OUTPUT_DIR / 'AUDIT_ontology_repairs.csv.gz')
    audit_cellosaurus = AuditWriter(OUTPUT_DIR / 'AUDIT_cellosaurus_propagations.csv.gz')
    audit_biology = AuditWriter(OUTPUT_DIR / 'AUDIT_biological_consistency.csv.gz')
    audit_conflicts = AuditWriter(OUTPUT_DIR / 'AUDIT_conflicts_preserved.csv.gz')
    writers = [audit_manual, audit_reassign, audit_ontology, audit_cellosaurus, audit_biology, audit_conflicts]
    try:
        metadata = read_csv(stage1)
        missing_columns = [column_label for column_label in FINAL_COLUMNS if column_label not in metadata.columns]
        if missing_columns:
            raise RuntimeError('Stage1 missing columns: ' + ', '.join(missing_columns))
        metadata = metadata[FINAL_COLUMNS].copy()
        input_rows = len(metadata)
        if metadata['run_accession'].duplicated().any():
            raise RuntimeError('Stage1 already contains duplicate run_accession')
        original = metadata.copy(deep=True)
        print(f'[STAGE1] {input_rows:,} runs / {len(metadata.columns)} columns')
        print('[REF] Parsing UBERON')
        uberon = build_human_uberon(UBERON_HUMAN, UBERON_BASIC)
        print('[REF] Parsing DOID')
        doid = parse_obo(DOID_OBO, 'DOID')
        print('[REF] Parsing CL')
        cell_ontology = parse_obo(CL_OBO, 'CL')
        print('[REF] Parsing Cellosaurus')
        cellosaurus = parse_cellosaurus(CELLOSAURUS)
        print(f'[REF] UBERON human={len(uberon.allowed):,}; DOID={len(doid.allowed):,}; CL={len(cell_ontology.allowed):,}; Cellosaurus={len(cellosaurus.entries):,}')
        human_taxon_filter(uberon, UBERON_BASIC, NCBITAXON_OBO)
        restrict_other_ontology_to_human_taxa(cell_ontology, CL_OBO)
        restrict_other_ontology_to_human_taxa(doid, DOID_OBO)
        set_references(uberon, cell_ontology, doid, cellosaurus)
        build_organ_graph(UBERON_BASIC)
        manual_rules = load_manual_rules()
        apply_manual_rules(metadata, manual_rules, audit_manual)
        guard_human_normalizations(metadata, original, audit_biology, 'manual_dictionary')
        apply_inference_mix(metadata, audit_reassign, audit_conflicts)
        recover_explicit_cell_type(metadata, original, cell_ontology, cellosaurus, audit_biology)
        repair_ontology_column(metadata, 'biopsy_site', 'bs_uberon_code', uberon, audit_ontology)
        repair_ontology_column(metadata, 'organ', 'organ_uberon_code', uberon, audit_ontology)
        repair_ontology_column(metadata, 'cell_type', 'cl_code', cell_ontology, audit_ontology)
        repair_ontology_column(metadata, 'disease', 'do_code', doid, audit_ontology)
        validate_anatomical_domain(metadata, uberon, audit_biology)
        repair_cellosaurus_codes(metadata, cellosaurus, audit_ontology)
        propagate_cellosaurus(metadata, cellosaurus, cell_ontology, uberon, doid, manual_rules, audit_cellosaurus)
        correct_is_cancer_from_cellosaurus(metadata, cellosaurus, audit_biology)
        export_cellosaurus_cancer_inventories(metadata, cellosaurus)
        conservative_healthy_cancer(metadata, cellosaurus, doid, audit_biology)
        normalize_closed_vocabularies(metadata, audit_biology)
        normalize_treatment_time_column(metadata, audit_biology)
        harmonize_treatment_ancillaries(metadata, audit_biology)
        normalize_biopsy_type(metadata, audit_biology)
        validate_extreme_ages(metadata, audit_biology)
        apply_blood_sample_guard(metadata, uberon, audit_biology)
        infer_organ_from_biopsy(metadata, uberon, audit_biology)
        repair_ontology_column(metadata, 'biopsy_site', 'bs_uberon_code', uberon, audit_ontology)
        repair_ontology_column(metadata, 'organ', 'organ_uberon_code', uberon, audit_ontology)
        repair_ontology_column(metadata, 'cell_type', 'cl_code', cell_ontology, audit_ontology)
        repair_ontology_column(metadata, 'disease', 'do_code', doid, audit_ontology)
        repair_cellosaurus_codes(metadata, cellosaurus, audit_ontology)
        validate_anatomical_domain(metadata, uberon, audit_biology)
        synchronize_all_ontology_pairs(metadata, audit_ontology, uberon, doid, cell_ontology, cellosaurus)
        reconcile_direct_evidence(metadata, original, uberon, cell_ontology, doid, cellosaurus, audit_biology)
        reconcile_biological_annotations(metadata, original, uberon, cell_ontology, doid, cellosaurus, audit_biology)
        reconcile_identity_and_malignancy(metadata, original, cellosaurus, uberon, cell_ontology, doid, audit_biology)
        save_publication_review_tables(metadata)
        report_ontology_text_code_consistency(metadata, uberon, cell_ontology, doid, cellosaurus)
        confirm_species_candidates(metadata, cellosaurus)
        report_coverage_losses(metadata, original)
        BIOLOGICAL_REVIEW_NOTES['run_species'] = 'User-supplied human-only input cohort; sample taxonomy outside Script2 scope'
        metadata = metadata[FINAL_COLUMNS]
        write_column_statistics(metadata, OUTPUT_DIR / 'FINAL_column_statistics.csv')
        write_unique_summary(metadata, OUTPUT_DIR / 'FINAL_unique_values_summary.csv.gz')
        validation = publication_validation(metadata, input_rows, uberon, doid, cell_ontology, cellosaurus)
        with open(OUTPUT_DIR / 'FINAL_publication_validation.json', 'w', encoding='utf-8') as file_handle:
            json.dump(validation, file_handle, indent=2, ensure_ascii=False)
        write_all_failing_checks(validation)
        if validation['publication_gate'] == 'PASS':
            output = OUTPUT_FINAL
        else:
            output = OUTPUT_FAILED
        print(f'[WRITE] {output}')
        metadata.to_csv(output, index=False, compression='gzip')
        reference_files = [CELLOSAURUS, CL_OBO, DOID_OBO, DOID_OWL, NCBITAXON_OBO, UBERON_HUMAN, UBERON_BASIC, UBERON_OWL]
        manifest = {'stage1': {'path': str(stage1), 'sha256': sha256_file(stage1)}, 'references': {}, 'manual_directory': str(MANUAL_DIR), 'output': {'path': str(output), 'sha256': sha256_file(output)}, 'ontology_versions': {'uberon': uberon.version, 'doid': doid.version, 'cl': cell_ontology.version, 'cellosaurus': cellosaurus.version}, 'counts': dict(COUNTS), 'publication_gate': validation['publication_gate']}
        for reference_path in reference_files:
            if reference_path.exists():
                manifest['references'][reference_path.name] = {'path': str(reference_path), 'sha256': sha256_file(reference_path)}
        with open(OUTPUT_DIR / 'FINAL_manifest.json', 'w', encoding='utf-8') as file_handle:
            json.dump(manifest, file_handle, indent=2, ensure_ascii=False)
        print()
        print('=' * 79)
        print('METAPPUCCINO NORMALIZATION COMPLETE')
        print('=' * 79)
        print(f'Input runs      : {input_rows:,}')
        print(f'Output runs     : {len(metadata):,}')
        print(f"Publication gate: {validation['publication_gate']}")
        print(f'Output           : {output}')
        print('=' * 79)
        if validation['publication_gate'] != 'PASS':
            print('\nBLOCKERS:')
            for publication_blocker in validation['blockers']:
                print(' -', publication_blocker)
            print('\nThe FINAL_PUBLICATION filename was NOT created because an objective integrity gate failed.')
            sys.exit(2)
        return output
    finally:
        for audit_writer in writers:
            audit_writer.close()

##########################################################################################
# MAIN

if __name__ == '__main__':
    arguments = parse_arguments()
    if torch is None:
        raise ImportError('PyTorch is required for BOND normalization')
    output = arguments.base_path / 'normalized_metadata.csv.gz'
    if output.exists() and not arguments.overwrite:
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=arguments.base_path) as temporary:
        arguments.work_dir = Path(temporary)
        completed_paths = arguments.input or [assemble_inference(arguments.base_path, arguments.work_dir, arguments.verbose)]
        stage1_main(arguments, completed_paths)
        publication = apply_manual_normalization(arguments)
        os.replace(publication, output)
