##########################################################################################
# IMPORT

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

import pandas


##########################################################################################
# FUNCTIONS

REFERENCES = {'doid_owl': 'https://purl.obolibrary.org/obo/doid.owl', 'uberon': 'https://purl.obolibrary.org/obo/uberon.obo', 'doid': 'https://purl.obolibrary.org/obo/doid.obo', 'cl': 'https://purl.obolibrary.org/obo/cl.obo', 'cellosaurus': 'https://ftp.expasy.org/databases/cellosaurus/cellosaurus.txt', 'hancestro': 'https://raw.githubusercontent.com/EBISPOT/hancestro/v2025-04-01/hancestro.obo'}
BIO_FIELDS = ('organ', 'biopsy_site', 'cell_type', 'cell_line', 'disease', 'is_cancer', 'sex', 'age', 'biopsy_type', 'ethnicity', 'treatment', 'treatment_time', 'response', 'sequencing_source')
FIELDS = ('run_accession', 'study_accession', 'instrument_platform', 'library_selection', 'library_strategy', 'base_count', 'sequencing_source', 'biopsy_site', 'bs_uberon_code', 'biopsy_type', 'cell_line', 'cellosaurus_code', 'cell_type', 'cl_code', 'organ', 'organ_uberon_code', 'disease', 'do_code', 'is_cancer', 'treatment', 'treatment_time', 'response', 'age', 'sex', 'ethnicity')
UNKNOWN = {'', 'unknown', 'unk', 'n/a', 'na', 'nan', 'null', 'none', 'not available', 'not provided', 'not reported', 'unspecified', 'missing', 'not applicable'}
HEALTHY = {'healthy', 'normal', 'unaffected', 'healthy control', 'healthy donor'}
SEXES = {'male', 'female'}
ANATOMY_RELATIONS = {'is_a', 'part_of', 'bfo:0000050', 'located_in', 'ro:0001025'}
AGE_PATTERN = re.compile(r'([+]?[0-9]+(?:\.[0-9]+)?)\s*(years?|yrs?|yr|yo|y|months?|mos?|mo|weeks?|wks?|wk|days?|d)(?![a-z])', re.I)
CVCL_PATTERN = re.compile(r'CVCL_[A-Z0-9]+', re.I)
DIRECT_KEYS = {'cell_line', 'cell_type', 'tissue_lib', 'tissue_type', 'host_body_site', 'sampling_site', 'age', 'sex', 'host_phenotype', 'library_selection', 'library_strategy', 'sample_metadata_ncbi', 'library_construction_protocol', 'library_name', 'sample_title'}
RAW_FIELD_KEYS = {'sex': {'sex', 'gender', 'host sex', 'donor sex', 'biological sex'}, 'age': {'age', 'host age', 'donor age', 'age at collection', 'age at sampling', 'patient age'}, 'cell_line': {'cell line', 'cellline', 'cell line name'}, 'cell_type': {'cell type', 'celltype', 'cell subtype'}, 'organ': {'organ', 'tissue', 'tissue type', 'tissue of origin', 'tissue origin', 'tissue source', 'source tissue', 'body site', 'host body site', 'sampling site', 'anatomical site', 'anatomic site'}, 'disease': {'disease', 'disease state', 'disease status', 'disease stage', 'diagnosis', 'host phenotype', 'phenotype', 'health status', 'health state', 'condition', 'patient diagnosis'}, 'is_cancer': {'tumor status', 'tumour status', 'tumor type', 'tumour type', 'sample type'}, 'ethnicity': {'ethnicity', 'ancestry', 'race'}, 'treatment': {'treatment', 'drug treatment', 'intervention', 'exposure'}, 'treatment_time': {'time point', 'timepoint', 'treatment time', 'treatment duration', 'exposure time', 'incubation time'}, 'response': {'response', 'treatment response', 'drug response', 'clinical response', 'response status', 'recist response'}, 'biopsy_site': {'biopsy site', 'biopsy location', 'specimen site', 'specimen location', 'sample body site'}, 'biopsy_type': {'biopsy type', 'specimen type', 'specimen status', 'sample type'}, 'source_name': {'source name'}, 'protocol': {'library prep', 'library preparation', 'single cell protocol', 'capture method', 'library construction protocol'},}


#normalize text for comparisons
#read command line arguments
def make_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='normalized metadata table')
    parser.add_argument('--output', required=True, help='scored metadata table')
    parser.add_argument('--rules', required=True, help='confidence rules')
    parser.add_argument('--cache', required=True, help='reference and raw index cache')
    parser.add_argument('--raw', nargs='+', required=True, help='raw SRA metadata tables')
    parser.add_argument('--cellosaurus', default='', help='Cellosaurus reference')
    parser.add_argument('--uberon', default='', help='anatomy ontology')
    parser.add_argument('--doid', default='', help='disease ontology')
    parser.add_argument('--cl', default='', help='cell ontology')
    parser.add_argument('--hancestro', default='', help='ancestry ontology')
    parser.add_argument('--doid-owl', dest='doid_owl', default='', help='disease anatomy relations')
    parser.add_argument('--chunk-size', type=int, default=10000, help='rows per batch')
    parser.add_argument('--limit', type=int, default=0, help='maximum rows to score')
    parser.add_argument('--no-download', action='store_true', help='use local references')
    parser.add_argument('--force-raw-index', action='store_true', help='rebuild raw index')
    parser.add_argument('--allow-partial-raw', action='store_true', help='allow missing raw records')
    parser.add_argument('--allow-small-references', action='store_true', help='allow small test references')
    parser.add_argument('--allow-schema-drift', action='store_true', help='allow unexpected field values')
    parser.add_argument('--skip-schema-audit', action='store_true', help='skip field value checks')
    parser.add_argument('--semantic-model', default='', help='optional semantic model')
    parser.add_argument('--semantic-device', default='cpu', help='semantic model device')
    parser.add_argument('--semantic-revision', default='', help='semantic model revision')
    return parser.parse_args()


def norm(value):
    if value is None:
        return ''
    value = str(value).strip().lower().replace('\\_', '_')
    value = re.sub('[\u2010-\u2015]', '-', value)
    value = value.replace('_', ' ')
    return re.sub(r'\s+', ' ', value).strip(' \t\r\n;,|\'"')


#check whether values are informative
def known(value):
    return norm(value) not in UNKNOWN


#standardize reported sex
def sex_core(value):
    core = norm(value).rstrip('*').strip()
    return {'m':'male','f':'female'}.get(core, core)


#check inferred sex labels
def inferred_sex(value):
    parts = [part.strip() for part in norm(value).split(';')]
    labels = {part.removesuffix('*') for part in parts}
    return (len(parts) == len(labels) and labels <= SEXES
            and any(part.endswith('*') for part in parts))


#split informative annotation components
def pieces(value):
    return [normalized_part for normalized_part in (norm(raw_part) for raw_part in re.split(r'\s*[;|]\s*', str(value or ''))) if normalized_part and normalized_part not in UNKNOWN]


#standardize ontology identifiers
def code(value, prefix=None):
    identifier_text = str(value or '').strip().upper()
    pattern_match = re.fullmatch(r'(DOID|UBERON|CL|HANCESTRO)[:_](\d+)', identifier_text)
    if pattern_match:
        identifier_text = f'{pattern_match.group(1)}:{pattern_match.group(2)}'
    if prefix and not identifier_text.startswith(prefix + ':'):
        return None
    return identifier_text


#open compressed or plain text
def open_text(path):
    return gzip.open(path, 'rt', encoding='utf-8', errors='replace', newline='') if str(path).endswith('.gz') else open(path, 'r', encoding='utf-8', errors='replace', newline='')


#retrieve a missing reference
def obtain(url, path, allow_download):
    path = Path(path)
    if path.exists() and path.stat().st_size > 100:
        return path
    if not allow_download:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    download_request = Request(url, headers={'User-Agent': 'Metappuccino-confidence'})
    temporary_path = Path(str(path) + '.partial')
    with urlopen(download_request, timeout=180) as source, open(temporary_path, 'wb') as output_stream:
        while True:
            block = source.read(1024 * 1024)
            if not block:
                break
            output_stream.write(block)
    temporary_path.replace(path)
    return path


#fingerprint a reference file
def fingerprint(path):
    source_path = Path(path)
    info = source_path.stat()
    digest = hashlib.sha256()
    with open(source_path, 'rb') as source:
        while True:
            block = source.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return {'path': str(source_path.resolve()), 'size': info.st_size, 'mtime_ns': info.st_mtime_ns, 'sha256': digest.hexdigest()}


class Ontology:
    #initialize ontology indexes
    def __init__(self, path, prefix):
        self.prefix = prefix
        self.names = {}
        self.aliases = defaultdict(set)
        self.parents = defaultdict(set)
        self.rel = defaultdict(lambda: defaultdict(set))
        self.alt = {}
        self.obsolete = set()
        if path is not None:
            self.load(path)

    #read ontology term blocks
    def load(self, path):
        current_record = None
        #read the ontology term by term
        with open_text(path) as stream:
            for raw in stream:
                line = raw.rstrip('\r\n')
                if line == '[Term]':
                    if current_record is not None:
                        self.add(current_record)
                    current_record = defaultdict(list)
                    continue
                if line.startswith('['):
                    if current_record is not None:
                        self.add(current_record)
                    current_record = None
                    continue
                if current_record is not None and ': ' in line:
                    term_attribute = line.split(': ', 1)
                    attribute_name = term_attribute[0]
                    attribute_value = term_attribute[1]
                    current_record[attribute_name].append(attribute_value)
        if current_record is not None:
            self.add(current_record)

    #index one ontology term
    def add(self, block):
        term = code(next(iter(block.get('id', [''])), ''), self.prefix)
        if not term:
            return
        if norm(next(iter(block.get('is_obsolete', [''])), '')) == 'true':
            self.obsolete.add(term)
            return
        name = norm(next(iter(block.get('name', [''])), ''))
        self.names[term] = name
        self.aliases[name].add(term)
        for item in block.get('synonym', []):
            match = re.match(r'"((?:\\.|[^"\\])*)"', item)
            if match:
                self.aliases[norm(match.group(1).replace('\\"', '"'))].add(term)
        for item in block.get('alt_id', []):
            alternative_code = code(item, self.prefix)
            if alternative_code:
                self.alt[alternative_code] = term
        for item in block.get('is_a', []):
            parent_code = code(item.split()[0], self.prefix)
            if parent_code:
                self.parents[term].add(parent_code)
        for item in block.get('relationship', []):
            line_parts = item.split()
            if len(line_parts) >= 2:
                relation = norm(line_parts[0]).replace(' ', '_')
                target = code(line_parts[1])
                if target:
                    self.rel[term][relation].add(target)

    #resolve alternate ontology codes
    def canonical(self, item):
        ontology_code = code(item, self.prefix)
        ontology_code = self.alt.get(ontology_code, ontology_code)
        return ontology_code if ontology_code in self.names else None

    @lru_cache(maxsize=150000)
    #find codes for one label
    def resolve_one(self, value):
        return frozenset(self.aliases.get(norm(value), set()))

    #find codes for composite labels
    def resolve(self, value):
        found = set()
        for annotation_part in pieces(value):
            found.update(self.resolve_one(annotation_part))
        return found

    @lru_cache(maxsize=300000)
    #collect reachable parent terms
    def ancestors(self, term, relationship_key='is_a'):
        term = self.canonical(term)
        if not term:
            return frozenset()
        allowed = set(relationship_key.split('|'))
        result = set()
        queue = deque([term])
        while queue:
            current_code = queue.popleft()
            candidates = set(self.parents.get(current_code, ())) if 'is_a' in allowed else set()
            for relation_name in allowed - {'is_a'}:
                candidates.update(self.rel.get(current_code, {}).get(relation_name, ()))
            for parent_candidate in candidates:
                canonical_parent = self.alt.get(parent_candidate, parent_candidate)
                if canonical_parent not in result:
                    result.add(canonical_parent)
                    if canonical_parent in self.names:
                        queue.append(canonical_parent)
        return frozenset(result)

    @lru_cache(maxsize=300000)
    #compare two ontology terms
    def related(self, first_identifier, second_identifier, relationship_key='is_a'):
        left_code = self.canonical(first_identifier)
        right_code = self.canonical(second_identifier)
        if not left_code or not right_code:
            return None
        return left_code == right_code or right_code in self.ancestors(left_code, relationship_key) or left_code in self.ancestors(right_code, relationship_key)

    #compare sets of ontology terms
    def sets_related(self, left, right, relationship_key='is_a'):
        if not left or not right:
            return None
        #compare terms across both groups
        return any(self.related(left_identifier, right_identifier, relationship_key) for left_identifier in left for right_identifier in right)

    #check ancestry under a root
    def descendant(self, candidate, root):
        candidate_code = self.canonical(candidate)
        root_code = self.canonical(root)
        return bool(candidate_code and root_code and (root_code == candidate_code or root_code in self.ancestors(candidate_code, 'is_a')))

    #collect linked ontology targets
    def cross_targets(self, terms, prefix='UBERON', relation_keys=None):
        targets = set()
        for source_term in terms:
            for ancestor in {source_term} | set(self.ancestors(source_term, 'is_a')):
                for relation_name in (relation_keys or ('part_of', 'bfo:0000050', 'located_in', 'ro:0001025')):
                    targets.update(linked_code for linked_code in self.rel.get(ancestor, {}).get(relation_name, ()) if linked_code.startswith(prefix + ':'))
        return targets


#read disease location restrictions
def load_disease_locations_from_owl(path, ontology):
    if path is None:
        return 0
    from rdflib import Graph, URIRef, BNode, RDF, RDFS, OWL
    graph = Graph()
    graph.parse(str(path))
    location_properties = {'RO:0004026':'ro:0004026', 'RO:0004027':'ro:0004027'}
    location_count = 0
    #shorten ontology resource identifiers
    def compact(node):
        match = re.search(r'/(DOID|UBERON|RO)_(\d+)$', str(node))
        return f'{match.group(1)}:{match.group(2)}' if match else None
    #follow nested location restrictions
    def walk(node, seen):
        if node in seen or not isinstance(node, BNode):
            return set()
        seen.add(node)
        output = set()
        ontology_property = graph.value(node, OWL.onProperty)
        property_id = compact(ontology_property) if ontology_property is not None else None
        if property_id in location_properties:
            for predicate in (OWL.someValuesFrom, OWL.allValuesFrom, OWL.hasValue):
                for target_node in graph.objects(node, predicate):
                    target_id = compact(target_node)
                    if target_id and target_id.startswith('UBERON:'):
                        output.add((location_properties[property_id], target_id))
        from rdflib.collection import Collection
        for predicate in (OWL.intersectionOf, OWL.unionOf):
            for head in graph.objects(node, predicate):
                try:
                    for item in Collection(graph, head):
                        output.update(walk(item, seen))
                except (TypeError, ValueError):
                    pass
        return output
    for subject in graph.subjects(RDF.type, OWL.Class):
        disease_id = compact(subject)
        if not disease_id or not disease_id.startswith('DOID:') or disease_id not in ontology.names:
            continue
        for predicate in (RDFS.subClassOf, OWL.equivalentClass):
            for target in graph.objects(subject, predicate):
                for relation, site in walk(target, set()):
                    ontology.rel[disease_id][relation].add(site)
                    location_count += 1
    graph.close()
    return location_count


#standardize words for comparison
def canonical_tokens(text):
    normalized_text = norm(text).replace('–', '-').replace('—', '-')
    return re.sub(r'[^a-z0-9]+', ' ', normalized_text).strip()


#convert durations to seconds
def parse_duration_seconds(text):
    normalized_text = norm(text)
    pattern_match = re.fullmatch(r'([+]?(?:\d+(?:\.\d+)?|\.\d+))\s*(seconds?|secs?|sec|s|minutes?|mins?|min|hours?|hrs?|hr|h|days?|d|weeks?|wks?|wk|w|months?|mos?|mo|years?|yrs?|yr|y)', normalized_text)
    if not pattern_match:
        return None
    number = float(pattern_match.group(1))
    unit = pattern_match.group(2)
    if unit.startswith(('sec','s')):
        factor = 1
    elif unit.startswith(('min',)):
        factor = 60
    elif unit.startswith(('h','hr','hour')):
        factor = 3600
    elif unit.startswith(('d','day')):
        factor = 86400
    elif unit.startswith(('w','wk','week')):
        factor = 604800
    elif unit.startswith(('mo','month')):
        factor = 2629800
    else:
        factor = 31557600
    return number * factor


#identify explicit treatment status
def explicit_treatment_presence(value):
    normalized_text = canonical_tokens(value)
    if re.fullmatch(r'(untreated|unexposed|no treatment|without treatment|no drug|no drugs|not treated|unmedicated|vehicle only|vehicle treated)', normalized_text):
        return 'none'
    if re.fullmatch(r'(treated|drug treated|exposed|intervention)', normalized_text):
        return 'present'
    return None


#interpret reported response states
def response_state(value, configuration=None):
    response_text = canonical_tokens(value)
    source = (configuration or {}).get('response_semantics', {})
    observed = {canonical_tokens(response_label): response_label for response_label in source.get('normalized_values', ())}
    aliases = {canonical_tokens(response_alias): target for response_alias, target in source.get('raw_synonym_to_normalized', {}).items()}
    if response_text in observed:
        return observed[response_text]
    return aliases.get(response_text)


#identify incompatible response states
def response_conflict(left, right, configuration):
    left_state = response_state(left, configuration)
    right_state = response_state(right, configuration)
    if not left_state or not right_state:
        return False
    return any({left_state, right_state} == set(pair) for pair in configuration.get('response_semantics', {}).get('mutually_exclusive_pairs', ()))


#identify protocol sequencing evidence
def protocol_sequencing_evidence(raw):
    if raw is None:
        return None, 0
    sample_attributes_by_field = raw.get('attrs', {})
    values = [norm(attribute_value) for key in ('protocol','sample_label') for attribute_value, unused_source in sample_attributes_by_field.get(key, []) if known(attribute_value)]
    if not values:
        return None, 0
    joined = ' | '.join(values)
    tests = {'single cell droplet like': r'\b(?:10x\s+(?:genomics\s+)?chromium|chromium\s+(?:single\s+cell|next\s+gem)|drop[- ]?seq|in[- ]?drops|droplet[- ]?based|gem[- ]?x)\b', 'single cell plate like': r'\b(?:smart[- ]?seq(?:2|3)?|cel[- ]?seq2?|plate[- ]?based|fluidigm\s+c1)\b', 'spatial': r'\b(?:10x\s+visium|visium|xenium|geomx|merfish|spatial\s+transcriptom(?:e|ics))\b', 'bulk': r'\b(?:bulk[- ]?rna[- ]?seq|bulk\s+(?:transcriptom(?:e|ics)|sequencing|rnaseq))\b'}
    matches = [label for label, pattern in tests.items() if re.search(pattern, joined)]
    if len(matches) == 1:
        return matches[0], 5
    if len(matches) > 1:
        return None, 0
    if re.search(r'\b(?:single[- ]?cell|sc[- ]?rna[- ]?seq|scrnaseq)\b', joined):
        return 'single cell unknown', 4
    return None, 0


#compare anatomical label wording
def lexical_anatomy_compatible(left, right):
    left_label = canonical_tokens(left).replace(' ', '')
    right_label = canonical_tokens(right).replace(' ', '')
    if len(left_label) >= 4 and len(right_label) >= 4 and (left_label == right_label or left_label in right_label or right_label in left_label):
        return True
    left_tokens = [word_token for word_token in canonical_tokens(left).split() if len(word_token) >= 4]
    right_tokens = [word_token for word_token in canonical_tokens(right).split() if len(word_token) >= 4]
    return any(left_word == right_word or (len(left_word) >= 4 and len(right_word) >= 4 and (left_word.endswith(right_word) or right_word.endswith(left_word))) for left_word in left_tokens for right_word in right_tokens)


#interpret sample tumor status
def sample_neoplasm_status(value):
    normalized_text = canonical_tokens(value)
    if re.fullmatch(r'(malignant|cancer|cancerous|tumor|tumour|tumoral|tumor tissue|tumour tissue|tumor sample|tumour sample|primary tumor|primary tumour|metastatic tumor|metastatic tumour)', normalized_text):
        return 'tumor'
    if re.fullmatch(r'(normal|normal tissue|normal sample|healthy|healthy tissue|non tumor|non tumour|non tumoral|non malignant|non cancerous|adjacent normal|uninvolved)', normalized_text):
        return 'normal'
    return None


#check for mixed ancestry labels
def no_mixture_ancestry(value):
    attribute_value = canonical_tokens(value)
    return not re.search(r'\b(and|or|mixed|admixed|multiethnic|multiple|both|unknown|complex)\b', attribute_value)


#read human cell line records
def read_cellosaurus(path):
    records = {}
    aliases = defaultdict(set)
    current_record = defaultdict(list)

    #index one human cell line
    def save():
        if not current_record:
            return
        taxids = set()
        for record_line in current_record.get('OX', ()):
            taxids.update(re.findall(r'NCBI_TaxID=(\d+)', record_line))
        if taxids != {'9606'}:
            return
        accession = next(iter(current_record.get('AC', [''])), '').split(';')[0].strip().upper()
        if not re.fullmatch(r'CVCL_[A-Z0-9]+', accession):
            return
        name = norm(next(iter(current_record.get('ID', [''])), ''))
        synonym_names = {norm(record_component) for record_line in current_record.get('SY', ()) for record_component in record_line.split(';')}
        diseases = set()
        for item in current_record.get('DI', ()):
            line_parts = item.split(';')
            if len(line_parts) >= 3:
                diseases.add(norm(line_parts[-1]))
        sexes = {norm(record_component) for record_line in current_record.get('SX', ()) for record_component in record_line.split(';')} & SEXES
        parents = set()
        for record_line in current_record.get('HI', ()):
            parents.update(CVCL_PATTERN.findall(record_line.upper()))
        sites = set()
        celltypes = set()
        problem = False
        for record_line in current_record.get('CC', ()):
            if record_line.lower().startswith('derived from site:'):
                sites.update('UBERON:' + numeric_code for numeric_code in re.findall(r'UBERON[_:](\d+)', record_line, re.I))
            if 'cell type' in record_line.lower() or 'derived from cell' in record_line.lower():
                celltypes.update('CL:' + numeric_code for numeric_code in re.findall(r'\bCL[_:](\d+)', record_line, re.I))
            if re.match(r'\s*Problematic cell line\s*:', record_line, re.I):
                problem = True
        record = {'id': accession, 'name': name, 'synonyms': synonym_names, 'diseases': diseases, 'sexes': sexes, 'category': norm(next(iter(current_record.get('CA', [''])), '')), 'age': norm(next(iter(current_record.get('AG', [''])), '')), 'parents': parents, 'sites': sites, 'celltypes': celltypes, 'problem': problem}
        records[accession] = record
        unqualified = re.sub(r'\s*\[[^]]+\]\s*$', '', name).strip()
        #index names and synonyms together
        for key in ({name, unqualified, norm(accession)} | synonym_names):
            if key:
                aliases[key].add(accession)

    with open_text(path) as stream:
        for line in stream:
            if line.startswith('//'):
                save()
                current_record = defaultdict(list)
            elif len(line) > 5 and line[2:5] == '   ':
                current_record[line[:2]].append(line[5:].strip())
    save()
    known_ids = set(records)
    for source_record in records.values():
        source_record['parents'].intersection_update(known_ids)
    return records, aliases


#compare cell line ancestry
def related_cell_lines(first_accession, second_accession, records):
    if first_accession == second_accession:
        return True
    if first_accession not in records or second_accession not in records:
        return False
    for start, sought in ((first_accession, second_accession), (second_accession, first_accession)):
        visited = set()
        work = list(records[start]['parents'])
        while work:
            parent_accession = work.pop()
            if parent_accession == sought:
                return True
            if parent_accession in visited:
                continue
            visited.add(parent_accession)
            work.extend(records[parent_accession]['parents'] - visited)
    return False


#convert reported ages to years
def parse_age(value):
    normalized_text = norm(value).rstrip('*').strip()
    if normalized_text in UNKNOWN or re.search(r'\b(fetal|foetal|gestation|embryonic|gestational)\b|\d+\s*fw\b', normalized_text):
        return None
    if re.fullmatch(r'(\d+(?:\.\d+)?)', normalized_text):
        return float(normalized_text)
    matches = list(AGE_PATTERN.finditer(normalized_text))
    if not matches or re.sub(AGE_PATTERN, '', normalized_text).strip(' -+(),'):
        return None
    total = 0.0
    for age_match in matches:
        age_amount = float(age_match.group(1))
        unit = age_match.group(2).lower()
        if unit in {'y', 'yo', 'yr', 'yrs', 'year', 'years'}:
            total += age_amount
        elif unit in {'m', 'mo', 'mos', 'month', 'months'}:
            total += age_amount / 12
        elif unit in {'w', 'wk', 'wks', 'week', 'weeks'}:
            total += age_amount / 52.1775
        else:
            total += age_amount / 365.25
    return total


#identify meaningful age differences
def age_conflict(first_age, second_age, absolute=5.0, relative=0.2):
    return first_age is not None and second_age is not None and abs(first_age - second_age) >= max(absolute, relative * max(first_age, second_age, 1))


#extract typed sample attributes
def sample_attributes(raw_record):
    values = defaultdict(list)
    direct = {attribute_name: raw_record.get(attribute_name, '') for attribute_name in DIRECT_KEYS if attribute_name != 'sample_metadata_ncbi'}
    column_map = {'cell_line': 'cell_line', 'cell_type': 'cell_type', 'tissue_lib': 'organ', 'tissue_type': 'organ', 'host_body_site': 'organ', 'sampling_site': 'organ', 'age': 'age', 'sex': 'sex', 'host_phenotype': 'disease', 'library_construction_protocol': 'protocol'}
    for attribute_name, field in column_map.items():
        if known(direct.get(attribute_name, '')):
            values[field].append((norm(direct[attribute_name]), 'raw:' + attribute_name))
    sample = raw_record.get('sample_metadata_ncbi', '') or ''
    for token in re.split(r'[;\n\r]+', sample):
        pattern_match = re.match(r'^\s*([^:]{1,65})\s*:\s*(.*?)\s*$', token)
        if not pattern_match:
            continue
        attribute_name = re.sub(r'\s+', ' ', norm(pattern_match.group(1)).replace('-', ' '))
        attribute_value = norm(pattern_match.group(2))
        if not known(attribute_value):
            continue
        for field, synonyms in RAW_FIELD_KEYS.items():
            if attribute_name in synonyms:
                values[field].append((attribute_value, 'sample_metadata_ncbi:' + attribute_name))
    for key in ('sample_title', 'library_name'):
        if known(raw_record.get(key, '')):
            values['sample_label'].append((norm(raw_record[key]), 'raw:' + key))
    return dict(values)


#index raw records by accession
def build_raw_db(raw_paths, path, force=False):
    sources = [Path(raw_file_path) for raw_file_path in raw_paths if Path(raw_file_path).exists()]
    if not sources:
        return None, {'available': False, 'sources': []}
    source_fingerprints = [fingerprint(raw_file_path) for raw_file_path in sources]
    key = hashlib.sha256(json.dumps(source_fingerprints, sort_keys=True).encode()).hexdigest()
    database_path = Path(path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    valid = False
    if database_path.exists() and not force:
        index_connection = sqlite3.connect(database_path)
        try:
            stored = index_connection.execute("SELECT value FROM metadata WHERE key='sources_sha256'").fetchone()
            valid = bool(stored and stored[0] == key)
        except sqlite3.Error:
            valid = False
        finally:
            index_connection.close()
    if not valid:
        if database_path.exists():
            database_path.unlink()
        index_connection = sqlite3.connect(database_path)
        index_connection.execute('PRAGMA journal_mode=WAL')
        index_connection.execute('PRAGMA synchronous=NORMAL')
        index_connection.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)')
        index_connection.execute('CREATE TABLE raw(run TEXT PRIMARY KEY,attrs TEXT,library_selection TEXT,library_strategy TEXT,study_accession TEXT,instrument_platform TEXT,base_count TEXT)')
        count = 0
        #index records from each source
        for source in sources:
            with open_text(source) as handle:
                reader = csv.DictReader(handle, delimiter='\t')
                batch = []
                for record in reader:
                    run = str(record.get('run_accession', '') or '').strip()
                    if not re.fullmatch(r'[SED]RR\d+', run, re.I):
                        continue
                    attributes = sample_attributes(record)
                    batch.append((run, json.dumps(attributes, ensure_ascii=False, separators=(',', ':')), record.get('library_selection', ''), record.get('library_strategy', ''), record.get('study_accession', ''), record.get('instrument_platform', ''), record.get('base_count', '')))
                    if len(batch) >= 2000:
                        index_connection.executemany('INSERT OR REPLACE INTO raw VALUES(?,?,?,?,?,?,?)', batch)
                        index_connection.commit()
                        count += len(batch)
                        batch.clear()
                if batch:
                    index_connection.executemany('INSERT OR REPLACE INTO raw VALUES(?,?,?,?,?,?,?)', batch)
                    index_connection.commit()
                    count += len(batch)
        index_connection.execute('INSERT INTO metadata VALUES(?,?)', ('sources_sha256', key))
        index_connection.commit()
        index_connection.close()
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    return connection, {'available': True, 'sources': source_fingerprints, 'reused': valid}


#retrieve raw records in batches
def load_raw_batch(connection, runs):
    if connection is None:
        return {}
    found = {}
    for batch_start in range(0, len(runs), 800):
        items = list(dict.fromkeys(runs[batch_start:batch_start + 800]))
        if not items:
            continue
        placeholders = ','.join('?' for unused_accession in items)
        for source_record in connection.execute(f'SELECT * FROM raw WHERE run IN ({placeholders})', items):
            try:
                sample_attributes_by_field = json.loads(source_record['attrs'])
            except (TypeError, ValueError):
                sample_attributes_by_field = {}
            found[source_record['run']] = {'attrs': sample_attributes_by_field, 'study_accession': source_record['study_accession'], 'instrument_platform': source_record['instrument_platform'], 'library_selection': source_record['library_selection'], 'library_strategy': source_record['library_strategy'], 'base_count': source_record['base_count']}
    return found


#resolve field identifiers
def field_ids(row, label, code_field, ontology):
    codes = [ontology.canonical(ontology_code) for ontology_code in pieces(row.get(code_field, ''))]
    valid = {ontology_code for ontology_code in codes if ontology_code}
    return valid or ontology.resolve(row.get(label, ''))


#match labels with ontology codes
def ontology_pair(row, label, code_field, ontology):
    labels = pieces(row.get(label, ''))
    ids = pieces(row.get(code_field, ''))
    if not labels or not ids:
        return None
    normalized_codes = [ontology.canonical(annotation_value) for annotation_value in ids]
    if len(labels) != len(normalized_codes):
        return 'unequal_components'
    if any(annotation_value is None for annotation_value in normalized_codes):
        return 'unresolved_code'
    edges = defaultdict(list)
    for label_index, label_part in enumerate(labels):
        candidates = ontology.resolve_one(label_part)
        if not candidates:
            return 'unresolved_label'
        for code_index, ontology_code in enumerate(normalized_codes):
            if any(ontology.related(annotation_value, ontology_code, '|'.join(sorted(ANATOMY_RELATIONS)) if ontology.prefix == 'UBERON' else 'is_a') for annotation_value in candidates):
                edges[label_index].append(code_index)
    allocated = {}

    #find an available code
    def search(label_index, used):
        for code_index in edges[label_index]:
            if code_index in used:
                continue
            used.add(code_index)
            if code_index not in allocated or search(allocated[code_index], used):
                allocated[code_index] = label_index
                return True
        return False

    matched = sum(bool(search(label_index, set())) for label_index in range(len(labels)))
    if matched == len(labels):
        return 'match'
    return 'mismatch' if matched == 0 else 'partial'


#combine evidence across biological fields
def aggregate_evidence_row(row, scores, flags, configuration, basis=None):
    entries = {field: scores.get(field) for field in BIO_FIELDS if scores.get(field) is not None}
    if not entries:
        return {'score': None, 'informative_dimensions': 0}
    damaging = [flag for flag in flags if flag['score_cap'] is not None and flag['score_cap'] <= 3 and flag['fields']]
    cap_by_dimension = {}
    for flag in damaging:
        for field in flag['fields']:
            parent = configuration['row_aggregation']['code_to_dimension'].get(field, field)
            if parent in entries:
                cap_by_dimension[parent] = min(cap_by_dimension.get(parent, 5), flag['score_cap'])
    problem_groups = []
    #combine flags affecting shared fields
    for flag in damaging:
        affected = {configuration['row_aggregation']['code_to_dimension'].get(dimension_name, dimension_name) for dimension_name in flag['fields']} & set(entries)
        if not affected:
            continue
        overlaps = [group_index for group_index, group in enumerate(problem_groups) if group['dimensions'] & affected]
        group = {'dimensions': set(affected), 'cap': flag['score_cap'], 'rules': {flag['rule_id']}}
        for group_index in reversed(overlaps):
            old = problem_groups.pop(group_index)
            group['dimensions'].update(old['dimensions'])
            group['cap'] = min(group['cap'], old['cap'])
            group['rules'].update(old['rules'])
        change = True
        while change:
            change = False
            for group_index in reversed(range(len(problem_groups))):
                if group['dimensions'] & problem_groups[group_index]['dimensions']:
                    old = problem_groups.pop(group_index)
                    group['dimensions'].update(old['dimensions'])
                    group['cap'] = min(group['cap'], old['cap'])
                    group['rules'].update(old['rules'])
                    change = True
        problem_groups.append(group)
    critical = sum(issue_group['cap'] == 1 for issue_group in problem_groups)
    serious = sum(issue_group['cap'] <= 2 for issue_group in problem_groups)
    severe_dimensions = {dimension_name for dimension_name, cap in cap_by_dimension.items() if cap <= 2}
    moderate_dimensions = {dimension_name for dimension_name, cap in cap_by_dimension.items() if cap <= 3}
    basis = basis or {}
    corroborated = {dimension_name for dimension_name, field_score in entries.items() if field_score == 5}
    supported = {dimension_name for dimension_name, field_score in entries.items() if field_score >= 4}
    uncertain = {dimension_name for dimension_name, field_score in entries.items() if field_score == 3}
    direct_core = corroborated & {'organ','biopsy_site','cell_type','cell_line','disease','sex','age'}
    support_families = {name for name, fields in {'source': {'organ','biopsy_site','cell_type','cell_line','biopsy_type'}, 'clinical': {'disease','is_cancer','response'}, 'donor': {'sex','age','ethnicity'}, 'experiment': {'treatment','treatment_time','sequencing_source'}}.items() if fields & supported}
    independent_support = any((basis.get(dimension_name, '').startswith(('explicit_raw','raw_','independent_raw','anchored_','specific_raw')) or basis.get(dimension_name) in {'raw_unique_cellosaurus_identity','raw_explicit_biopsy_class_agreement'}) for dimension_name in supported)
    if critical >= 2 and len(severe_dimensions) >= 3:
        result = 1
    elif (critical >= 1 and len(severe_dimensions) >= 3) or serious >= 2:
        result = 2
    elif serious or len(moderate_dimensions) >= 3:
        result = 3
    elif moderate_dimensions:
        result = 4 if len(supported) >= 2 and (len(support_families) >= 2 or independent_support) else 3
    elif len(corroborated) >= 3 and len(direct_core) >= 2 and len(supported) >= 4 and len(uncertain) <= 1 and not any(confidence_flag['score_cap'] is not None and confidence_flag['fields'] for confidence_flag in flags):
        result = 5
    elif len(supported) >= 2 and (len(support_families) >= 2 or independent_support):
        result = 4
    else:
        result = 3
    if any(value <= 2 for value in entries.values()) and result > 3:
        result = 3
    return {'score': result, 'informative_dimensions': len(entries), 'independent_issue_groups': len(problem_groups), 'critical_issue_groups': critical, 'serious_issue_groups': serious, 'severely_affected_dimensions': sorted(severe_dimensions)}


class Scorer:
    #load rules and scoring references
    def __init__(self, rulefile, uberon, doid, cell_ontology, cell_records, cell_aliases, hancestro=None):
        configuration = json.loads(Path(rulefile).read_text(encoding='utf-8'))
        self.config = configuration
        self.rules = {scoring_rule['id']: scoring_rule for scoring_rule in configuration['rules']}
        self.uberon = uberon
        self.doid = doid
        self.cell_ontology = cell_ontology
        self.hancestro = hancestro if hancestro is not None else Ontology(None, 'HANCESTRO')
        self.cells = cell_records
        self.aliases = cell_aliases
        self.cancer_root = configuration['parameters']['doid_cancer_root']
        self.max_age = float(configuration['parameters']['age_max_postnatal_years'])
        self.abs_age_difference = float(configuration['parameters']['age_age_difference_absolute_years'])
        self.rel_age_difference = float(configuration['parameters']['age_age_difference_relative'])
        self.anatomy_key = '|'.join(sorted(ANATOMY_RELATIONS))
        self.known_counts = Counter()
        self.scoring_counts = Counter()
        self.warning_counts = Counter()
        self.raw_found = 0
        self.semantic = None
        self.semantic_cache = {}
        self.semantic_threshold = float(configuration.get('semantic_checks', {}).get('cosine_below', 0.3))

    #cache embeddings for unseen labels
    def prepare_semantic(self, rows):
        if self.semantic is None:
            return
        field_values = {str(row[field_name]).strip() for row in rows for field_name in ('disease','organ') if known(row.get(field_name,''))}
        missing = sorted(field_values - set(self.semantic_cache))
        if missing:
            embeddings = self.semantic.encode(missing, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
            for item, vector in zip(missing, embeddings):
                self.semantic_cache[item] = vector

    #compare disease and organ embeddings
    def semantic_cosine(self, disease, organ):
        disease_label = str(disease).strip()
        organ_label = str(organ).strip()
        if not known(disease_label) or not known(organ_label):
            return None
        disease_vector = self.semantic_cache.get(disease_label)
        organ_vector = self.semantic_cache.get(organ_label)
        if disease_vector is None or organ_vector is None:
            return None
        return float(disease_vector @ organ_vector)

    #describe a triggered scoring rule
    def annotate(self, rule_id, detail='', fields=None, evidence=''):
        rule_definition = self.rules[rule_id]
        return {'rule_id': rule_id, 'severity': rule_definition['severity'], 'score_cap': rule_definition['score_cap'], 'fields': fields or rule_definition.get('fields', []), 'row_dimensions': rule_definition.get('row_dimensions', []), 'detail': str(detail)[:600], 'evidence': evidence}

    #score one metadata record
    def score(self, row, raw):
        flags = {}
        #merge repeated rule findings
        def add(rule_id, detail='', fields=None, evidence=''):
            flag_record = self.annotate(rule_id, detail, fields, evidence)
            key = (rule_id, tuple(flag_record['fields']))
            if key not in flags:
                flags[key] = flag_record
            elif flag_record['detail'] and flag_record['detail'] not in flags[key]['detail']:
                flags[key]['detail'] = (flags[key]['detail'] + ' | ' + flag_record['detail'])[:600]
        self.check_schema(row, add)
        self.check_ontology(row, add)
        #check dependent biological annotations
        self.check_cross(row, add)
        self.check_open_categories(row, add)
        chosen = self.check_cellosaurus(row, add)
        if raw is not None:
            self.raw_found += 1
            self.check_raw(row, raw, chosen, add)
            self.check_raw_extended(row, raw, add)
        evidence = self.evidence_coverage(row, raw, chosen)
        support_result = self.usability_support(row, raw, chosen, evidence)
        scores = support_result[0]
        basis = support_result[1]
        self.add_contextual_support(row, raw, chosen, scores, basis, add)
        normalized = sorted(flags.values(), key=lambda confidence_flag: (confidence_flag['score_cap'] if confidence_flag['score_cap'] is not None else 6, confidence_flag['rule_id']))
        owner = self.config['row_aggregation']['code_to_dimension']
        #attach scores to ontology codes
        for code_field, label in owner.items():
            scores[code_field] = scores.get(label) if known(row.get(code_field, '')) and scores.get(label) is not None else (3 if known(row.get(code_field, '')) else None)
        selected_identity_verified = False
        if len(chosen) == 1 and raw is not None:
            candidate_groups = [self.cell_candidates(attribute_value) for attribute_value, unused_source in raw.get('attrs', {}).get('cell_line', []) if known(attribute_value)]
            selected_identity_verified = bool(candidate_groups and any(group == {chosen[0]['id']} for group in candidate_groups))
        #apply rule limits after scoring
        for flag in normalized:
            rule_id = flag['rule_id']
            if rule_id in ('CVCL_RAW_DONOR_SEX', 'CVCL_SEX', 'CVCL_AGE'):
                desired = 'age' if rule_id == 'CVCL_AGE' else 'sex'
                flag['fields'] = [desired] if desired in flag['fields'] else []
                if (desired == 'sex' and basis.get('sex') == 'explicit_raw_sex_agreement') or (desired == 'age' and basis.get('age') == 'explicit_raw_age_agreement'):
                    flag['score_cap'] = None
                    flag['severity'] = 'info'
            if rule_id in ('CVCL_RAW_DISEASE', 'CVCL_RAW_CELLTYPE_DISAMBIGUATION') and selected_identity_verified:
                flag['fields'] = [field_name for field_name in flag['fields'] if field_name not in ('cell_line', 'cellosaurus_code')]
            if rule_id == 'RAW_SEX_CONFLICT' and len(chosen) == 1 and sex_core(row.get('sex', '')) in chosen[0]['sexes']:
                flag['score_cap'] = 2
                flag['severity'] = 'strong'
            if rule_id in ('SEX_REPRO_ANATOMY',) and basis.get('sex') == 'explicit_raw_sex_agreement':
                flag['fields'] = [field for field in flag['fields'] if field != 'sex']
            if flag['score_cap'] is None or not flag['fields']:
                self.warning_counts[rule_id] += 1
                continue
            self.scoring_counts[rule_id] += 1
            for field in flag['fields']:
                if field in scores and scores[field] is not None:
                    scores[field] = min(scores[field], flag['score_cap'])
        for code_field, label in owner.items():
            if scores.get(code_field) is not None and scores.get(label) is not None:
                shared = min(scores[code_field], scores[label])
                scores[code_field] = shared
                scores[label] = shared
        penalized = set()
        for flag in normalized:
            if flag['score_cap'] is not None:
                penalized.update(owner.get(field_name, field_name) for field_name in flag['fields'])
        not_corrob = sorted(field_name for field_name in BIO_FIELDS if scores.get(field_name) == 3 and field_name not in penalized and basis.get(field_name) in ('unverified_annotation', 'not_informative'))
        if not_corrob:
            normalized.append(self.annotate('EVIDENCE_NOT_CORROBORATED', 'No direct sample-level match or sufficiently specific independent contextual support recognized for the listed fields', not_corrob, 'lack_of_recognized_support_not_biological_error'))
            self.warning_counts['EVIDENCE_NOT_CORROBORATED'] += 1
        aggregated = aggregate_evidence_row(row, scores, normalized, self.config, basis)
        return {'row_score':aggregated['score'],'fields':scores,'flags':normalized,'support_basis':basis,'evidence':evidence}

    #apply contextual evidence to scores
    def add_contextual_support(self, row, raw, cells, scores, basis, add):
        #raise supported field scores
        def lift(field, target, reason):
            if scores.get(field) is not None and scores[field] < target:
                scores[field] = target
                basis[field] = reason

        anatomy = field_ids(row, 'organ', 'organ_uberon_code', self.uberon)
        site = field_ids(row, 'biopsy_site', 'bs_uberon_code', self.uberon)
        cell_type_ids = field_ids(row, 'cell_type', 'cl_code', self.cell_ontology)
        disease = field_ids(row, 'disease', 'do_code', self.doid)
        sample_attributes_by_field = raw.get('attrs', {}) if raw is not None else {}
        raw_anatomy = set()
        for value, unused_source in sample_attributes_by_field.get('organ', []) + sample_attributes_by_field.get('biopsy_site', []):
            raw_anatomy.update(self.uberon.resolve(value))
        if anatomy and site and self.uberon.sets_related(anatomy, site, self.anatomy_key) is True:
            lift('organ', 4, 'anatomical_context_consistency')
            lift('biopsy_site', 4, 'anatomical_context_consistency')
        if cell_type_ids and (anatomy or site):
            locations = {self.uberon.canonical(annotation_value) for annotation_value in self.cell_ontology.cross_targets(cell_type_ids)} - {None}
            if locations and self.uberon.sets_related(locations, anatomy | site, self.anatomy_key) is True:
                lift('cell_type', 4, 'celltype_anatomy_consistency')
        disease_locations = {self.uberon.canonical(annotation_value) for annotation_value in self.doid.cross_targets(disease, 'UBERON', ('ro:0004026', 'ro:0004027'))} - {None}
        if disease_locations and (anatomy or site):
            if self.uberon.sets_related(disease_locations, anatomy | site, self.anatomy_key) is True:
                lift('disease', 4, 'disease_anatomy_consistency')
                lift('organ', 4, 'disease_anatomy_consistency')
            elif anatomy and self.uberon.sets_related(disease_locations, anatomy, self.anatomy_key) is False:
                add('DISEASE_ORGAN_CONTEXT', 'disease location=' + ','.join(sorted(disease_locations)[:4]) + '; organ=' + str(row.get('organ', '')) + '; site=' + str(row.get('biopsy_site', '')), ['disease', 'organ'], 'ontology_context_not_exclusion')
                if norm(row.get('biopsy_type', '')) == 'primary' and norm(row.get('cell_line', '')) == 'primary tissue':
                    uncertain = [field for field in ('organ', 'disease') if scores.get(field) == 4 and not basis.get(field, '').startswith('explicit_raw_')]
                    if uncertain:
                        add('DISEASE_ORGAN_UNCERTAINTY', 'nonexclusive disease-anatomy context requires review', uncertain, 'ontology_context_not_exclusion')
        if self.semantic is not None and disease_locations and anatomy and norm(row.get('biopsy_type','')) == 'primary' and norm(row.get('cell_line','')) == 'primary tissue':
            mismatch = self.uberon.sets_related(disease_locations, anatomy, self.anatomy_key) is False
            matches_site = not site or self.uberon.sets_related(anatomy, site, self.anatomy_key) is True
            if mismatch and matches_site and norm(row.get('organ','')) not in {'blood'}:
                similarity = self.semantic_cosine(row.get('disease',''), row.get('organ',''))
                if similarity is not None and similarity < self.semantic_threshold:
                    add('LOW_DISEASE_ORGAN_SEMANTIC_CONTEXT', f'cosine={similarity:.3f}; ontology_disease_site_mismatch; primary tissue without metastatic context', ['disease','organ'], 'low_similarity_plus_structured_doid_uberon_context')
        cancer = norm(row.get('is_cancer', ''))
        healthy = norm(row.get('disease', '')) in HEALTHY
        malignant = any(self.doid.descendant(annotation_value, self.cancer_root) for annotation_value in disease)
        if cancer == 'false' and healthy:
            lift('is_cancer', 4, 'healthy_disease_context')
        elif cancer == 'true' and malignant and norm(row.get('biopsy_type', '')) in ('primary', 'metastasis'):
            lift('is_cancer', 4, 'malignant_disease_context')
        biopsy_type = norm(row.get('biopsy_type', ''))
        raw_types = [norm(attribute_value) for attribute_value, unused_source in sample_attributes_by_field.get('biopsy_type', []) if known(attribute_value)]
        raw_status = [norm(attribute_value) for attribute_value, unused_source in sample_attributes_by_field.get('is_cancer', []) if known(attribute_value)]
        raw_labels = [norm(attribute_value) for attribute_value, unused_source in sample_attributes_by_field.get('sample_label', []) if known(attribute_value)]
        if biopsy_type == 'primary':
            if norm(row.get('cell_line', '')) == 'primary tissue':
                lift('biopsy_type', 4, 'primary_tissue_material_consistency')
            if raw_anatomy and self.uberon.sets_related(raw_anatomy, anatomy | site, self.anatomy_key) is True and norm(row.get('cell_line', '')) == 'primary tissue':
                lift('biopsy_type', 4, 'direct_raw_tissue_primary_context')
        elif biopsy_type == 'blood':
            blood = self.uberon.resolve('blood')
            final_anatomy = anatomy | site
            if blood and final_anatomy and self.uberon.sets_related(blood, final_anatomy, self.anatomy_key) is True:
                lift('biopsy_type', 4, 'blood_sample_anatomy')
                if raw_anatomy and self.uberon.sets_related(blood, raw_anatomy, self.anatomy_key) is True:
                    lift('biopsy_type', 4, 'raw_blood_anatomy_supports_biopsy_type')
        elif biopsy_type == 'metastasis':
            if any(re.search(r'\bmetastat(?:ic|is|ases)\b', value) for value in raw_status + raw_types + raw_labels):
                lift('biopsy_type', 4, 'sample_level_metastatic_context')
        if norm(row.get('cell_line', '')) == 'primary tissue' and not known(row.get('cellosaurus_code', '')):
            if raw_anatomy and self.uberon.sets_related(raw_anatomy, anatomy | site, self.anatomy_key) is True:
                lift('cell_line', 4, 'source_material_primary_tissue')
        protocol_evidence = protocol_sequencing_evidence(raw)
        category = protocol_evidence[0]
        evidence_strength = protocol_evidence[1]
        source = norm(row.get('sequencing_source', ''))
        if category and category == source:
            lift('sequencing_source', evidence_strength, 'specific_raw_protocol_classification' if evidence_strength == 5 else 'raw_single_cell_without_specific_platform')
        if scores.get('response') is not None and raw is not None:
            final_state = response_state(row.get('response', ''), self.config)
            candidates = [norm(attribute_value) for key in ('response', 'sample_label') for attribute_value, unused_source in sample_attributes_by_field.get(key, []) if known(attribute_value)]
            sample_text = ' | '.join(candidates)
            if final_state and candidates and final_state in {'progressive','stable','responder','non-responder','resistant','sensitive','control'}:
                aliases = [(alias, state) for alias, state in self.config['response_semantics']['raw_synonym_to_normalized'].items() if state == final_state]
                aliases.append((final_state, final_state))
                has_match = any(re.search(r'(?<![a-z0-9])'+re.escape(canonical_tokens(alias))+r'(?![a-z0-9])',canonical_tokens(sample_text)) for alias, unused_source in aliases if len(canonical_tokens(alias)) >= 5)
                if has_match and not any(response_conflict(final_state, attribute_value, self.config) for attribute_value in candidates):
                    lift('response', 4, 'raw_sample_description_response_context')
        if scores.get('treatment_time') is not None and scores.get('treatment') is not None:
            if parse_duration_seconds(row.get('treatment_time', '')) is not None and scores['treatment'] >= 4:
                lift('treatment_time', 4, 'supported_treatment_duration')
    #measure available evidence by field
    def evidence_coverage(self, row, raw, cells):
        informative = {field_name for field_name in BIO_FIELDS if known(row.get(field_name, ''))}
        raw_fields = set()
        ref_fields = set()
        internal_fields = set()
        if raw is not None:
            sample_attributes_by_field = raw.get('attrs', {})
            for field in informative:
                items = sample_attributes_by_field.get(field, [])
                if field == 'sex':
                    valid = any(sex_core(attribute_value) in SEXES for attribute_value, unused_source in items)
                elif field == 'age':
                    valid = any(parse_age(attribute_value) is not None for attribute_value, unused_source in items)
                elif field in {'organ', 'biopsy_site'}:
                    valid = any(self.uberon.resolve(attribute_value) for attribute_value, unused_source in sample_attributes_by_field.get('organ', [])) if self.uberon.names else False
                elif field == 'cell_line':
                    valid = any(len(self.cell_candidates(attribute_value)) == 1 and (not cells or next(iter(self.cell_candidates(attribute_value))) == cells[0]['id']) for attribute_value, unused_source in items)
                elif field in {'disease', 'cell_type'}:
                    reference_ontology = self.doid if field == 'disease' else self.cell_ontology
                    valid = any(reference_ontology.resolve(attribute_value) for attribute_value, unused_source in items) if reference_ontology.names else False
                else:
                    valid = any(known(attribute_value) for attribute_value, unused_source in items)
                if valid:
                    raw_fields.add(field)
            if 'biopsy_site' in informative and 'organ' in raw_fields:
                raw_fields.add('biopsy_site')
            if 'sequencing_source' in informative and sample_attributes_by_field.get('protocol'):
                raw_fields.add('sequencing_source')
        identity_verified = False
        if len(cells) == 1 and raw is not None:
            raw_line_names = [norm(attribute_value) for attribute_value,unused_source in raw.get('attrs',{}).get('cell_line',[]) if known(attribute_value)]
            identity_verified = bool(raw_line_names and all(self.cell_candidates(attribute_value) == {cells[0]['id']} for attribute_value in raw_line_names))
        if len(cells) == 1 and identity_verified:
            for field in ('cell_line', 'sex', 'age', 'disease', 'cell_type', 'organ', 'biopsy_site', 'is_cancer'):
                if field in informative:
                    if field == 'cell_line' or (field == 'sex' and cells[0]['sexes']) or (field == 'age' and cells[0]['age']) or (field == 'disease' and cells[0]['diseases']) or (field == 'cell_type' and cells[0]['celltypes']) or (field in ('organ', 'biopsy_site') and cells[0]['sites']) or (field == 'is_cancer' and cells[0]['category']):
                        ref_fields.add(field)
        for label, code_field, reference_ontology in (('organ','organ_uberon_code',self.uberon),('biopsy_site','bs_uberon_code',self.uberon),('cell_type','cl_code',self.cell_ontology),('disease','do_code',self.doid)):
            if label in informative and reference_ontology.names and known(row.get(code_field,'')) and ontology_pair(row,label,code_field,reference_ontology) == 'match':
                internal_fields.add(label)
        independent = raw_fields | ref_fields
        raw_field_count = len(raw_fields - {'cell_line'})
        grade = 'A' if raw_field_count >= 3 and identity_verified else ('B' if raw_field_count >= 2 or (raw_field_count >= 1 and identity_verified) else ('C' if independent else 'D'))
        return {'raw': sorted(raw_fields), 'reference': sorted(ref_fields), 'ontology_internal': sorted(internal_fields), 'independent': sorted(independent), 'unverified': sorted(informative - independent), 'grade': grade}

    #score support for each annotation
    def usability_support(self, row, raw, chosen, evidence):
        config = self.config['trust_scoring']
        score = {}
        basis = {}
        for field in BIO_FIELDS:
            if known(row.get(field, '')):
                score[field] = int(config['informative_unverified_score'])
                basis[field] = 'unverified_annotation'
            else:
                score[field] = None
                basis[field] = 'not_informative'

        #raise scores with stronger evidence
        def upgrade(field, value, reason):
            if score.get(field) is not None and int(value) > score[field]:
                score[field] = int(value)
                basis[field] = reason

        #reward evidence from reference records
        for field in evidence.get('reference', []):
            upgrade(field, config['anchored_reference_score'], 'anchored_cellosaurus_reference')
        for field in evidence.get('ontology_internal', []):
            upgrade(field, config['ontology_label_code_match_score'], 'internally_consistent_ontology')

        if norm(row.get('cell_line','')) == 'primary tissue' and not known(row.get('cellosaurus_code','')):
            if norm(row.get('biopsy_type', '')) == 'primary':
                upgrade('cell_line', config['primary_tissue_status_score'], 'primary_tissue_material_consistency')
        elif score.get('cell_line') is not None and len(chosen) == 1:
            final_alias = norm(row.get('cell_line',''))
            if len(self.cell_candidates(final_alias)) == 1:
                upgrade('cell_line', 4, 'cellosaurus_identity_possible_not_raw_confirmed')

        if raw is not None:
            sample_attributes_by_field = raw.get('attrs', {})
            for field in BIO_FIELDS:
                if score.get(field) is None:
                    continue
                typed = [(norm(attribute_value), evidence_source) for attribute_value,evidence_source in sample_attributes_by_field.get(field,[]) if known(attribute_value)]
                if field == 'biopsy_site' and not typed:
                    if any(known(attribute_value) for attribute_value,unused_source in sample_attributes_by_field.get('organ',[])):
                        upgrade(field, 4, 'raw_anatomical_context_not_site_confirmation')
                if field == 'cell_line':
                    if norm(row['cell_line']) == 'primary tissue':
                        if any(norm(attribute_value) == 'primary tissue' for attribute_value,unused_source in typed):
                            upgrade(field,5,'raw_primary_tissue_status')
                        continue
                    final_code = [str(annotation_value).strip().upper().replace(' ', '_') for annotation_value in pieces(row.get('cellosaurus_code',''))]
                    if len(chosen)==1 and final_code and any(len(self.cell_candidates(attribute_value)) == 1 and chosen[0]['id'] in self.cell_candidates(attribute_value) for attribute_value,unused_source in typed):
                        upgrade(field,5,'raw_unique_cellosaurus_identity')
                    elif typed and any(canonical_tokens(attribute_value)==canonical_tokens(row[field]) for attribute_value,unused_source in typed):
                        if len(self.cell_candidates(row[field])) == 1:
                            upgrade(field,5,'raw_unambiguous_cell_line_name')
                        else:
                            upgrade(field,4,'raw_cell_line_name_ambiguous')
                    continue
                if field == 'sex':
                    if any(sex_core(attribute_value) == sex_core(row[field]) and sex_core(attribute_value) in SEXES for attribute_value,unused_source in typed):
                        upgrade(field,5,'explicit_raw_sex_agreement')
                    continue
                if field == 'age':
                    age = parse_age(row[field])
                    if age is not None and any(parse_age(attribute_value) is not None and abs(age-parse_age(attribute_value)) <= max(0.02, 0.005*max(1.0,age)) for attribute_value,unused_source in typed):
                        upgrade(field,5,'explicit_raw_age_agreement')
                    elif typed and any(canonical_tokens(attribute_value)==canonical_tokens(row[field]) for attribute_value,unused_source in typed):
                        upgrade(field,5,'explicit_raw_age_stage_agreement')
                    continue
                if field == 'treatment_time':
                    annotated_duration_seconds=parse_duration_seconds(row[field])
                    for attribute_value,evidence_source in typed:
                        raw_duration_seconds=parse_duration_seconds(attribute_value)
                        if annotated_duration_seconds is not None and raw_duration_seconds is not None and abs(annotated_duration_seconds-raw_duration_seconds) <= max(1.0,0.001*max(abs(annotated_duration_seconds),abs(raw_duration_seconds))):
                            strong=any(token in evidence_source for token in ('treatment time','treatment duration','exposure time','incubation time'))
                            upgrade(field,5 if strong else 4,'explicit_raw_duration_agreement' if strong else 'generic_raw_timepoint_agreement')
                        elif canonical_tokens(attribute_value)==canonical_tokens(row[field]):
                            upgrade(field,4,'raw_timepoint_text_agreement')
                    continue
                if field == 'is_cancer':
                    expected=norm(row[field])
                    for attribute_value,evidence_source in typed:
                        status=sample_neoplasm_status(attribute_value)
                        if (expected=='true' and status=='tumor') or (expected=='false' and status=='normal'):
                            upgrade(field,4,'raw_sample_tumor_status_context')
                        elif expected == norm(attribute_value):
                            upgrade(field,5,'raw_explicit_cancer_status_agreement')
                    continue
                if field == 'biopsy_type':
                    state = norm(row[field])
                    if any(norm(attribute_value) == state for attribute_value, unused_source in typed):
                        upgrade(field, 5, 'raw_explicit_biopsy_class_agreement')
                    elif state == 'metastasis' and any(re.search(r'\bmetastat(?:ic|is|ases)\b', norm(attribute_value)) for attribute_value, unused_source in typed):
                        upgrade(field, 5, 'raw_explicit_metastatic_class')
                    continue
                if field == 'sequencing_source':
                    protocol_evidence = protocol_sequencing_evidence(raw)
                    category = protocol_evidence[0]
                    evidence_strength = protocol_evidence[1]
                    if category and category == norm(row[field]):
                        upgrade(field, evidence_strength, 'specific_raw_protocol_classification' if evidence_strength == 5 else 'raw_single_cell_without_specific_platform')
                    elif any(canonical_tokens(attribute_value)==canonical_tokens(row[field]) for attribute_value,unused_source in typed):
                        upgrade(field,5,'raw_explicit_sequencing_source')
                    continue
                if field=='response':
                    if any(canonical_tokens(attribute_value)==canonical_tokens(row[field]) for attribute_value,unused_source in typed):
                        upgrade(field,5,'raw_response_text_agreement')
                    elif any(response_state(attribute_value, self.config) is not None and response_state(attribute_value, self.config) == response_state(row[field], self.config) for attribute_value,unused_source in typed):
                        upgrade(field,4,'raw_response_category_agreement')
                    continue
                if field=='treatment':
                    if any(canonical_tokens(attribute_value)==canonical_tokens(row[field]) for attribute_value,unused_source in typed):
                        upgrade(field,5,'raw_treatment_text_agreement')
                    elif any(explicit_treatment_presence(attribute_value) is not None and explicit_treatment_presence(attribute_value) == explicit_treatment_presence(row[field]) for attribute_value,unused_source in typed):
                        upgrade(field,4,'raw_treatment_status_agreement')
                    continue
                if field in ('organ','biopsy_site','cell_type','disease','ethnicity'):
                    if any(canonical_tokens(attribute_value)==canonical_tokens(row[field]) for attribute_value,unused_source in typed):
                        upgrade(field,5,'explicit_raw_text_agreement')
                        continue
                    reference_ontology = self.uberon if field in ('organ','biopsy_site') else (self.cell_ontology if field=='cell_type' else (self.doid if field=='disease' else self.hancestro))
                    if reference_ontology.names:
                        final_ids=reference_ontology.resolve(row[field])
                        raw_identifiers=set().union(*(reference_ontology.resolve(attribute_value) for attribute_value,unused_source in typed)) if typed else set()
                        if final_ids and raw_identifiers:
                            if final_ids == raw_identifiers and len(final_ids)==1:
                                upgrade(field,5,'explicit_raw_ontology_equivalence')
                            elif reference_ontology.sets_related(final_ids,raw_identifiers) is True:
                                upgrade(field,4,'raw_ontology_related_nonidentical')
        return score,basis

    #compare annotations with sample evidence
    def check_sample_evidence(self, row, raw, chosen, add):
        if raw is None:
            return
        sample_attributes_by_field = raw.get('attrs', {})
        #collect raw field values
        def field_values(field):
            return [norm(attribute_value) for attribute_value, unused_source in sample_attributes_by_field.get(field, []) if known(attribute_value)]
        for label, term, reference_ontology, rule in (('organ','organ',self.uberon,'RAW_ORGAN_PROVEN'),('biopsy_site','organ',self.uberon,'RAW_SITE_PROVEN')):
            if not reference_ontology.names or not field_values(term) or not known(row.get(label,'')):
                continue
            typed = set().union(*(reference_ontology.resolve(attribute_value) for attribute_value in field_values(term)))
            target = field_ids(row,label,'organ_uberon_code' if label == 'organ' else 'bs_uberon_code',reference_ontology)
            if not typed or not target or reference_ontology.sets_related(typed,target,self.anatomy_key) is not False:
                continue
            if any(lexical_anatomy_compatible(raw_anatomy_label, row[label]) for raw_anatomy_label in field_values(term)):
                continue
            if label == 'biopsy_site' and norm(row.get('biopsy_type','')) == 'metastasis':
                add('RAW_SITE_CONTEXT', f'raw={field_values(term)[:3]}; final={row[label]}', [label])
            elif label == 'biopsy_site' and known(row.get('cell_line','')) and norm(row['cell_line']) != 'primary tissue':
                add('RAW_SITE_CONTEXT', f'raw={field_values(term)[:3]}; final={row[label]}', [label])
            else:
                if label == 'organ' and known(row.get('cell_line','')) and norm(row['cell_line']) != 'primary tissue':
                    add('RAW_ORGAN_CELL_LINE_CONTEXT', f'raw={field_values(term)[:3]}; final organ={row[label]}', [label], 'sample_raw')
                else:
                    add(rule, f'raw typed tissue={field_values(term)[:3]}; final={row[label]}', [label], 'sample_raw')
        raw_names = field_values('cell_line')
        if chosen and len(chosen) == 1 and raw_names:
            chosen_record = chosen[0]
            candidate_set = set().union(*(self.cell_candidates(attribute_value) for attribute_value in raw_names))
            typed_sex = {sex_core(attribute_value) for attribute_value in field_values('sex') if sex_core(attribute_value) in SEXES}
            raw_tissue = field_values('organ')
            raw_celltype = field_values('cell_type')
            raw_disease = field_values('disease')
            positive_alts = set()
            negative_selected = set()
            if len(typed_sex) == 1 and chosen_record['sexes'] and not typed_sex.intersection(chosen_record['sexes']):
                negative_selected.add('sex')
                for alternative in candidate_set - {chosen_record['id']}:
                    if typed_sex.intersection(self.cells[alternative]['sexes']):
                        positive_alts.add(alternative)
            if self.doid.names:
                disease_ids = set().union(*(self.doid.resolve(attribute_value) for attribute_value in raw_disease + [term_token for term_token in raw_tissue if not self.uberon.resolve(term_token)]))
                assigned_ids = set().union(*(self.doid.resolve(annotation_value) for annotation_value in chosen_record['diseases'])) if chosen_record['diseases'] else set()
                if disease_ids and assigned_ids and self.doid.sets_related(disease_ids,assigned_ids) is False:
                    negative_selected.add('disease')
                for alternative in candidate_set - {chosen_record['id']}:
                    alt_ids = set().union(*(self.doid.resolve(annotation_value) for annotation_value in self.cells[alternative]['diseases'])) if self.cells[alternative]['diseases'] else set()
                    if disease_ids and alt_ids and self.doid.sets_related(disease_ids,alt_ids) is True:
                        positive_alts.add(alternative)
            if self.cell_ontology.names and raw_celltype:
                typed_types = set().union(*(self.cell_ontology.resolve(attribute_value) for attribute_value in raw_celltype))
                assigned_types = {self.cell_ontology.canonical(annotation_value) for annotation_value in chosen_record['celltypes']}
                assigned_types.discard(None)
                if typed_types and assigned_types and self.cell_ontology.sets_related(typed_types,assigned_types) is False:
                    negative_selected.add('cell_type')
                for alternative in candidate_set - {chosen_record['id']}:
                    alternative_types = {self.cell_ontology.canonical(annotation_value) for annotation_value in self.cells[alternative]['celltypes']}
                    alternative_types.discard(None)
                    if typed_types and alternative_types and self.cell_ontology.sets_related(typed_types,alternative_types) is True:
                        positive_alts.add(alternative)
            if raw_celltype and chosen_record['category'] == 'cancer cell line':
                ct_tokens = {term_token for attribute_value in raw_celltype for term_token in re.findall(r'[a-z]{4,}',attribute_value)}
                for alternative in candidate_set - {chosen_record['id']}:
                    other = self.cells[alternative]
                    if other['category'] not in ('finite cell line','transformed cell line','induced pluripotent stem cell','embryonic stem cell'):
                        continue
                    desc_tokens = {term_token for term_token in re.findall(r'[a-z]{4,}',other['name'])}
                    if ct_tokens & desc_tokens - {'human','cell','cells','line','stem'}:
                        positive_alts.add(alternative)
                        negative_selected.add('cell_type')
            if positive_alts and negative_selected:
                alternative_rule_id = 'CVCL_ALTERNATIVE_STRONG' if len(negative_selected) >= 2 else 'CVCL_ALTERNATIVE_SUPPORTED'
                add(alternative_rule_id, f'raw={raw_names[:3]}; assigned={chosen_record["id"]}; alternatives={sorted(positive_alts)[:8]}; incompatible evidence={sorted(negative_selected)}', ['cell_line','cellosaurus_code']+sorted(negative_selected), 'independent_sample_fields')
            chosen_aliases = {chosen_record['name']} | set(chosen_record['synonyms'])
            raw_punctuation_compatible = any(re.sub(r'[^a-z0-9]','',attribute_value) == re.sub(r'[^a-z0-9]','',alias) for attribute_value in raw_names for alias in chosen_aliases)
            if candidate_set and chosen_record['id'] not in candidate_set and not raw_punctuation_compatible and all(not related_cell_lines(chosen_record['id'],candidate_accession,self.cells) for candidate_accession in candidate_set):
                add('RAW_CELL_LINE_DISJOINT',f'raw={raw_names[:3]}; final={chosen_record["id"]}', ['cell_line','cellosaurus_code'], 'sample_raw')
            if (chosen_record['category'] == 'cancer cell line' and raw_celltype and candidate_set and chosen_record['id'] in candidate_set and positive_alts):
                add('CVCL_CATEGORY_ALTERNATIVE', f'raw cell type={raw_celltype[:3]}; chosen={chosen_record["id"]}; alternative={sorted(positive_alts)[:4]}',['cell_line','cellosaurus_code','cell_type'],'sample_raw')
        if raw_names and norm(row.get('cell_line','')) == 'primary tissue':
            resolved = [self.cell_candidates(attribute_value) for attribute_value in raw_names]
            if resolved and any(len(candidates) == 1 for candidates in resolved):
                add('RAW_LINE_AS_PRIMARY',f'RAW cell line={raw_names[:3]}; final cell_line=primary tissue',['cell_line'],'sample_raw')
        if self.cell_ontology.names:
            raw_types = set().union(*(self.cell_ontology.resolve(attribute_value) for attribute_value in field_values('cell_type'))) if field_values('cell_type') else set()
            if not raw_types:
                raw_types = field_ids(row,'cell_type','cl_code',self.cell_ontology)
            locations = {self.uberon.canonical(annotation_value) for annotation_value in self.cell_ontology.cross_targets(raw_types)}
            locations.discard(None)
            final_organ = field_ids(row,'organ','organ_uberon_code',self.uberon)
            if locations and final_organ and self.uberon.sets_related(locations,final_organ,self.anatomy_key) is False:
                add('CELLTYPE_ANATOMY_REVIEW',f'CL derived anatomical site={sorted(locations)[:5]}; final organ={row.get("organ","")}', ['cell_type','organ'],'cell_ontology')
        if self.uberon.names and norm(row.get('biopsy_type','')) == 'primary' and norm(row.get('cell_line','')) == 'primary tissue':
            if field_values('organ') and known(row.get('organ','')) and known(row.get('biopsy_site','')):
                raw_organ_ids = set().union(*(self.uberon.resolve(attribute_value) for attribute_value in field_values('organ')))
                annotated_organ_ids = field_ids(row,'organ','organ_uberon_code',self.uberon)
                annotated_site_ids = field_ids(row,'biopsy_site','bs_uberon_code',self.uberon)
                if raw_organ_ids and annotated_organ_ids and annotated_site_ids and self.uberon.sets_related(raw_organ_ids,annotated_organ_ids,self.anatomy_key) is True and self.uberon.sets_related(raw_organ_ids,annotated_site_ids,self.anatomy_key) is False:
                    add('RAW_SITE_PROVEN',f'primary tissue RAW={field_values("organ")[:2]}; annotated site={row["biopsy_site"]}',['biopsy_site'],'sample_raw')
        raw_status = ' '.join(field_values('is_cancer') + field_values('organ'))
        if norm(row.get('is_cancer','')) == 'true' and norm(row.get('cell_line','')) == 'primary tissue':
            if re.search(r'\b(normal|healthy|non[- ]?tumou?r|uninvolved|adjacent normal)\b',raw_status) and not re.search(r'\b(versus|vs|comparison)\b',raw_status):
                add('RAW_NORMAL_SAMPLE_CANCER',f'RAW sample tissue={raw_status[:200]}; final is_cancer=true',['is_cancer'],'sample_raw')
        protocol_evidence = protocol_sequencing_evidence(raw)
        category = protocol_evidence[0]
        evidence_strength = protocol_evidence[1]
        evidence_source = norm(row.get('sequencing_source', ''))
        if category and evidence_strength == 5 and category != evidence_source:
            if (category == 'spatial' and evidence_source != 'spatial') or (category == 'single cell droplet like' and evidence_source in ('bulk','single cell plate like')) or (category == 'single cell plate like' and evidence_source in ('bulk','single cell droplet like')) or (category == 'bulk' and evidence_source not in ('bulk','single cell unknown')):
                add('RAW_PROTOCOL_SEQSRC', 'Explicit library protocol indicates '+category+'; final='+evidence_source, ['sequencing_source'],'raw_sample_protocol')
        if field_values('treatment_time') and known(row.get('treatment_time','')):
            direct = {norm(annotation_value) for annotation_value in field_values('treatment_time')}
            final = norm(row['treatment_time'])
            if final not in direct and not (parse_duration_seconds(final) is not None and any(parse_duration_seconds(attribute_value) is not None and abs(parse_duration_seconds(attribute_value)-parse_duration_seconds(final)) <= max(60,0.02*max(parse_duration_seconds(attribute_value),parse_duration_seconds(final),1)) for attribute_value in direct)):
                add('RAW_TREATMENT_TIME_REVIEW',f'raw={sorted(direct)[:3]}; final={final}', ['treatment_time'],'sample_raw')
        for name in ('treatment','response','ethnicity'):
            if name in sample_attributes_by_field and known(row.get(name,'')):
                original = {norm(attribute_value) for attribute_value,unused_source in sample_attributes_by_field[name] if known(attribute_value)}
                if original and norm(row[name]) not in original:
                    if name == 'treatment':
                        target = explicit_treatment_presence(row[name])
                        if target is not None and all(explicit_treatment_presence(annotation_value) == target for annotation_value in original):
                            continue
                    if name == 'response':
                        target = response_state(row[name], self.config)
                        if target is not None and all(response_state(annotation_value, self.config) == target for annotation_value in original):
                            continue
                    add('RAW_OPEN_FIELD_DIFFERENCE',f'{name}: RAW={sorted(original)[:3]}; final={row[name]}',[name],'sample_raw')

    #check annotation category consistency
    def check_open_categories(self, row, add):
        for target, expected_ontology, other in (('cell_type', self.cell_ontology, (self.uberon, self.doid)), ('organ', self.uberon, (self.cell_ontology, self.doid)), ('biopsy_site', self.uberon, (self.cell_ontology, self.doid)), ('disease', self.doid, (self.cell_ontology, self.uberon)), ('ethnicity', self.hancestro, (self.cell_ontology, self.uberon, self.doid)), ('treatment', None, (self.cell_ontology, self.uberon, self.doid)), ('response', None, (self.cell_ontology, self.uberon, self.doid)), ('treatment_time', None, (self.cell_ontology, self.uberon, self.doid)),):
            value = row.get(target, '')
            if not known(value) or len(pieces(value)) != 1:
                continue
            if expected_ontology is not None and expected_ontology.resolve(value):
                continue
            domains = sorted({reference_term.prefix for reference_term in other if reference_term.names and reference_term.resolve(value)})
            if domains:
                if target in ('cell_type', 'organ', 'biopsy_site', 'disease') and len(domains) == 1:
                    add('BIO_CATEGORY_LEAK', f'{target}={value}; resolves to {domains[0]}, not expected category', [target], 'authoritative_ontology')
                elif target in ('ethnicity','treatment','response','treatment_time') and len(domains) == 1:
                    add('AUX_CATEGORY_LEAK', f'{target}={value}; resolves to {domains[0]}', [target], 'authoritative_ontology')
        for target in ('treatment', 'response', 'ethnicity'):
            text = row.get(target, '')
            if known(text) and parse_duration_seconds(text) is not None:
                add('AUX_TEMPORAL_VALUE_LEAK', f'{target}={text}; contains duration normally belonging to treatment_time', [target], 'generic_duration_parser')
        if known(row.get('ethnicity','')) and sex_core(row['ethnicity']) in SEXES:
            add('ETHNICITY_SEX_VALUE_LEAK', f'ethnicity={row["ethnicity"]}; value belongs to sex field', ['ethnicity'], 'normalized_closed_vocabulary')
        if known(row.get('cell_type', '')) and not self.cell_ontology.resolve(row['cell_type']) and self.uberon.resolve(row['cell_type']):
            if any(code(reference_term) and code(reference_term).startswith('UBERON:') for reference_term in pieces(row.get('cl_code',''))):
                add('CELLTYPE_TISSUE_AS_CELL', f'cell_type={row["cell_type"]}; cl_code={row["cl_code"]}', ['cell_type', 'cl_code'], 'authoritative_ontology')
        disease_ids = field_ids(row, 'disease', 'do_code', self.doid)
        organ_ids = field_ids(row, 'organ', 'organ_uberon_code', self.uberon)
        if not (disease_ids and organ_ids and self.doid.names and self.uberon.names):
            return
        locations = {self.uberon.canonical(reference_term) for reference_term in self.doid.cross_targets(disease_ids, 'UBERON', ('ro:0004026', 'ro:0004027', 'disease_has_location', 'disease_has_inflammation_site'))}
        locations.discard(None)
        site_ids = field_ids(row, 'biopsy_site', 'bs_uberon_code', self.uberon)
        site_match = self.uberon.sets_related(locations, site_ids, self.anatomy_key) if site_ids else None
        if locations and site_match is not True and self.uberon.sets_related(locations, organ_ids, self.anatomy_key) is False:
            add('DISEASE_ORGAN_CONTEXT', f'disease={row["disease"]}; disease-site UBERON={sorted(locations)[:6]}; organ={row["organ"]}; biopsy_site={row.get("biopsy_site", "")}', ['disease', 'organ'], 'doid_disease_location')

    #check additional raw evidence
    def check_raw_extended(self, row, raw, add):
        sample_attributes_by_field = raw.get('attrs', {})
        #collect unique raw values
        def values(key):
            return sorted({norm(attribute_value) for attribute_value, unused_source in sample_attributes_by_field.get(key, ()) if known(attribute_value)})
        raw_biopsy = values('biopsy_site')
        if raw_biopsy and known(row.get('biopsy_site','')):
            raw_ids = set().union(*(self.uberon.resolve(attribute_value) for attribute_value in raw_biopsy))
            final_ids = field_ids(row, 'biopsy_site', 'bs_uberon_code', self.uberon)
            if raw_ids and final_ids and self.uberon.sets_related(raw_ids, final_ids, self.anatomy_key) is False and not any(lexical_anatomy_compatible(raw_site_label,row['biopsy_site']) for raw_site_label in raw_biopsy):
                add('RAW_EXPLICIT_SITE_CONFLICT', f'Explicit RAW specimen site={raw_biopsy[:3]}; final={row["biopsy_site"]}', ['biopsy_site'], 'raw_typed_sample')
        raw_btype = values('biopsy_type')
        if len(raw_btype) == 1 and known(row.get('biopsy_type','')):
            attribute_value = raw_btype[0]
            annotated_biopsy_type = norm(row['biopsy_type'])
            if re.fullmatch(r'(metastatic|metastasis|metastatic tumor|metastatic tumour|metastatic tissue)', attribute_value) and annotated_biopsy_type == 'primary':
                add('RAW_BIOPSY_TYPE_CONFLICT', f'RAW biopsy_type={attribute_value}; final={annotated_biopsy_type}', ['biopsy_type'], 'raw_typed_sample')
        raw_cancer = values('is_cancer')
        interpreted = {sample_neoplasm_status(annotation_value) for annotation_value in raw_cancer} - {None}
        final_status = norm(row.get('is_cancer',''))
        if interpreted == {'tumor'} and norm(row.get('biopsy_type','')) == 'primary' and norm(row.get('cell_line','')) == 'primary tissue':
            disease_ids = field_ids(row,'disease','do_code',self.doid)
            organ_codes = field_ids(row,'organ','organ_uberon_code',self.uberon)
            disease_locations = {self.uberon.canonical(term_token) for term_token in self.doid.cross_targets(disease_ids, 'UBERON', ('ro:0004026','ro:0004027'))} if disease_ids else set()
            disease_locations.discard(None)
            if disease_locations and organ_codes and self.uberon.sets_related(disease_locations,organ_codes,self.anatomy_key) is False:
                add('DISEASE_PRIMARY_ORGAN_REVIEW', f'RAW tumor-status=confirmed; DOID locations={sorted(disease_locations)[:4]}; organ={row["organ"]}', ['organ','disease'], 'raw_sample_and_doid')
        if len(interpreted) == 1 and final_status in ('true', 'false'):
            state = next(iter(interpreted))
            if (state == 'tumor' and final_status == 'false') or (state == 'normal' and final_status == 'true'):
                add('RAW_CANCER_STATUS_OPPOSED', f'RAW tumor status={raw_cancer[:3]}; final={final_status}', ['is_cancer'], 'raw_typed_sample')
        raw_times = values('treatment_time')
        final_time = parse_duration_seconds(row.get('treatment_time', ''))
        if raw_times and final_time is not None:
            candidates = [parse_duration_seconds(annotation_value) for annotation_value in raw_times]
            candidates = [attribute_value for attribute_value in candidates if attribute_value is not None]
            if candidates and all(abs(attribute_value-final_time) > max(60.0, 0.02*max(attribute_value, final_time, 1)) for attribute_value in candidates):
                explicit_duration = any(evidence_source.endswith(('treatment duration','treatment time','exposure time','incubation time')) for unused_source,evidence_source in sample_attributes_by_field.get('treatment_time',()))
                if explicit_duration:
                    add('RAW_TIME_DIFFERENT_DURATION', f'RAW={raw_times[:3]}; final={row["treatment_time"]}', ['treatment_time'], 'raw_typed_sample')
                else:
                    add('RAW_TIME_CONTEXT_REVIEW', f'RAW timepoint={raw_times[:3]}; final treatment_time={row["treatment_time"]}', ['treatment_time'], 'raw_sample_timepoint')
        raw_treatments = values('treatment')
        final_treatment = row.get('treatment','')
        if len(raw_treatments) == 1 and known(final_treatment):
            raw_state = explicit_treatment_presence(raw_treatments[0])
            final_state = explicit_treatment_presence(final_treatment)
            if raw_state and final_state and raw_state != final_state:
                add('RAW_TREATMENT_PRESENCE_OPPOSED', f'RAW={raw_treatments[0]}; final={final_treatment}', ['treatment'], 'raw_typed_sample')
            elif raw_state is not None and raw_state == final_state:
                pass
            elif raw_state == 'none' and final_state is None and canonical_tokens(final_treatment) not in {'control','baseline','vehicle','vehicle control'}:
                add('RAW_TREATMENT_UNTREATED_REVIEW', f'RAW={raw_treatments[0]}; final={final_treatment}', ['treatment'], 'raw_typed_sample')
            elif canonical_tokens(raw_treatments[0]) != canonical_tokens(final_treatment):
                add('RAW_TREATMENT_SEMANTIC_REVIEW', f'RAW={raw_treatments[0]}; final={final_treatment}', ['treatment'], 'raw_typed_sample')
        raw_response = values('response')
        final_response = response_state(row.get('response', ''), self.config)
        raw_responses = {response_state(annotation_value, self.config) for annotation_value in raw_response} - {None}
        if final_response and len(raw_responses) == 1 and any(response_conflict(row.get('response', ''), annotation_value, self.config) for annotation_value in raw_response):
            raw_times = values('treatment_time')
            final_time = norm(row.get('treatment_time',''))
            same_time = bool(raw_times and known(final_time) and any((canonical_tokens(annotation_value) == canonical_tokens(final_time)) or (parse_duration_seconds(annotation_value) is not None and parse_duration_seconds(final_time) is not None and abs(parse_duration_seconds(annotation_value) - parse_duration_seconds(final_time)) <= 1.0) for annotation_value in raw_times))
            if same_time:
                add('RAW_RESPONSE_STATE_CONFLICT', f'RAW={raw_response[:2]}; final={row["response"]}; same timepoint confirmed', ['response'], 'raw_typed_sample')
            else:
                add('RAW_RESPONSE_SEMANTIC_REVIEW', f'Potentially distinct temporal response states: RAW={raw_response[:2]}; final={row["response"]}', ['response'], 'raw_typed_sample')
        elif raw_response and known(row.get('response','')) and norm(row['response']) not in raw_response:
            if not (final_response and raw_responses == {final_response}):
                add('RAW_RESPONSE_SEMANTIC_REVIEW', f'RAW={raw_response[:2]}; final={row["response"]}', ['response'], 'raw_typed_sample')
        raw_ethnicities = values('ethnicity')
        final_ethnicity = row.get('ethnicity','')
        if raw_ethnicities and known(final_ethnicity) and self.hancestro.names:
            raw_groups = [self.hancestro.resolve(annotation_value) for annotation_value in raw_ethnicities]
            raw_groups = [annotation_value for annotation_value in raw_groups if annotation_value]
            final_groups = self.hancestro.resolve(final_ethnicity)
            if raw_groups and final_groups and no_mixture_ancestry(final_ethnicity) and all(no_mixture_ancestry(annotation_value) for annotation_value in raw_ethnicities):
                related = [self.hancestro.sets_related(annotation_value, final_groups) for annotation_value in raw_groups]
                if related and all(annotation_value is False for annotation_value in related):
                    add('RAW_ANCESTRY_DIFFERENCE', f'RAW={raw_ethnicities[:3]}; final={final_ethnicity}', ['ethnicity'], 'raw_typed_sample_hancestro')
        if raw_ethnicities and known(final_ethnicity) and canonical_tokens(final_ethnicity) not in {canonical_tokens(annotation_value) for annotation_value in raw_ethnicities}:
            add('RAW_ANCESTRY_SEMANTIC_REVIEW', f'RAW={raw_ethnicities[:3]}; final={final_ethnicity}', ['ethnicity'], 'raw_typed_sample')

    #check field formats and vocabulary
    def check_schema(self, row, add):
        if known(row['run_accession']) and not re.fullmatch(r'[SED]RR\d+', row['run_accession'], re.I):
            add('RUN_FORMAT', row['run_accession'], ['run_accession'])
        for field, allowed in self.config['closed_vocabularies'].items():
            value = norm(row.get(field, ''))
            if value not in UNKNOWN and value not in allowed and not (field == 'sex' and inferred_sex(value)):
                add('SCHEMA_VALUE', f'{field}={value}', [field])
        if inferred_sex(row.get('sex', '')):
            add('INFERRED_SEX_MARKER', row['sex'], ['sex'])
        if known(row['base_count']):
            try:
                reported_value = float(row['base_count'])
                if not math.isfinite(reported_value) or reported_value < 0:
                    add('BASE_INVALID', row['base_count'], ['base_count'])
                elif reported_value == 0:
                    add('BASE_ZERO', row['base_count'], ['base_count'])
            except ValueError:
                add('BASE_INVALID', row['base_count'], ['base_count'])
        if known(row['age']):
            age = parse_age(row['age'])
            if re.match(r'^\s*-\s*\d+(?:\.\d+)?\s*(?:years?|yrs?|yr|y|months?|mos?|mo|weeks?|wks?|wk|days?|d)?\s*$', norm(row['age'])):
                add('AGE_IMPOSSIBLE', row['age'], ['age'])
            elif age is not None and (age < 0 or age > self.max_age):
                add('AGE_IMPOSSIBLE', row['age'], ['age'])
            elif age is not None and age > 110:
                add('AGE_UNUSUAL', row['age'], ['age'])
        if re.search(r'^\s*-\d+\s*(?:d|days?|h|hours?|w|weeks?|m|months?|y|years?)\b', str(row['treatment_time']), re.I):
            add('TIME_BEFORE_BASELINE', row['treatment_time'], ['treatment_time'])
        if not known(row['cell_line']) and known(row['cellosaurus_code']):
            add('CVCL_WITHOUT_LINE', row['cellosaurus_code'], ['cell_line', 'cellosaurus_code'])
        if norm(row['cell_line']) == 'primary tissue' and known(row['cellosaurus_code']):
            add('CVCL_ON_PRIMARY', row['cellosaurus_code'], ['cell_line', 'cellosaurus_code'])
        for field_name in ('organ', 'biopsy_site', 'disease', 'cell_type', 'cell_line', 'cellosaurus_code'):
            parts = pieces(row[field_name])
            if len(parts) > 1 and len(parts) != len(set(parts)):
                add('DUPLICATE_VALUE', field_name, [field_name])

    #check ontology labels and codes
    def check_ontology(self, row, add):
        for label, code_name, reference_ontology in (('organ', 'organ_uberon_code', self.uberon), ('biopsy_site', 'bs_uberon_code', self.uberon), ('disease', 'do_code', self.doid), ('cell_type', 'cl_code', self.cell_ontology)):
            field_values = pieces(row[code_name])
            for value in field_values:
                ontology_code = code(value)
                if not re.fullmatch(rf'{reference_ontology.prefix}:\d+', ontology_code or ''):
                    add('ONTO_INVALID_CODE', f'{code_name}={value}', [code_name])
                elif reference_ontology.names and not reference_ontology.canonical(value):
                    add('ONTO_ABSENT_CODE', f'{code_name}={value}', [code_name])
            if reference_ontology.names:
                result = ontology_pair(row, label, code_name, reference_ontology)
                if result == 'mismatch':
                    add('ONTO_LABEL_CODE_CONFLICT', f'{label}={row[label]} / {code_name}={row[code_name]}', [label, code_name])
                elif result in {'partial', 'unequal_components'}:
                    add('ONTO_PARTIAL', f'{label}={row[label]} / {code_name}={row[code_name]} ({result})', [label, code_name])

    #check consistency across biological fields
    def check_cross(self, row, add):
        organ_ids = field_ids(row, 'organ', 'organ_uberon_code', self.uberon)
        sites = field_ids(row, 'biopsy_site', 'bs_uberon_code', self.uberon)
        sex = sex_core(row['sex'])
        biopsy_type = norm(row['biopsy_type'])
        cancer = norm(row['is_cancer'])
        disease = norm(row['disease'])
        if organ_ids and sites and self.uberon.sets_related(organ_ids, sites, self.anatomy_key) is False:
            if biopsy_type == 'primary' and norm(row['cell_line']) == 'primary tissue':
                add('ANATOMY_UNRESOLVED', f'organ={row["organ"]}; biopsy_site={row["biopsy_site"]}', ['organ', 'biopsy_site', 'biopsy_type'])
            else:
                add('ANATOMY_UNRESOLVED', f'organ={row["organ"]}; biopsy_site={row["biopsy_site"]}', ['organ', 'biopsy_site'])
        if sex in SEXES and self.uberon.names:
            male = self.config['parameters']['reproductive_roots']['male']
            female = self.config['parameters']['reproductive_roots']['female']
            fetal_support = self.uberon.resolve('placenta') | self.uberon.resolve('chorion')
            for field, ids in (('organ', organ_ids), ('biopsy_site', sites)):
                if fetal_support and any(self.uberon.related(anatomy_code, fetal_structure, self.anatomy_key) is True for anatomy_code in ids for fetal_structure in fetal_support):
                    continue
                male_side = any(self.uberon.related(anatomy_code, male, self.anatomy_key) for anatomy_code in ids)
                female_side = any(self.uberon.related(anatomy_code, female, self.anatomy_key) for anatomy_code in ids)
                if male_side != female_side and ((male_side and sex == 'female') or (female_side and sex == 'male')):
                    add('SEX_REPRO_ANATOMY', f'sex={sex}; {field}={row[field]}', ['sex', field])
        diseases = field_ids(row, 'disease', 'do_code', self.doid)
        cancer_disease = any(self.doid.descendant(disease_code, self.cancer_root) for disease_code in diseases)
        if cancer_disease and cancer == 'false':
            add('CANCER_STATUS_CONTEXT', f'disease={row["disease"]}; is_cancer=false', ['disease', 'is_cancer'])
        if disease in HEALTHY and cancer == 'true':
            add('HEALTHY_CANCER_CONTEXT', 'disease=healthy; is_cancer=true', ['disease', 'is_cancer'])
        if biopsy_type == 'metastasis' and cancer == 'false':
            add('METASTASIS_STATUS', 'biopsy_type=metastasis; is_cancer=false', ['biopsy_type', 'is_cancer'])
        if biopsy_type == 'metastasis' and disease in HEALTHY:
            add('METASTASIS_HEALTHY', 'biopsy_type=metastasis; disease=healthy', ['biopsy_type', 'disease'])
        if disease in UNKNOWN and cancer == 'false':
            self.known_counts['unknown_disease_false_cancer'] += 1

    #find candidate cell lines
    def cell_candidates(self, value):
        return set(self.aliases.get(norm(value), set()))

    #select matching cell line records
    def chosen_cell_records(self, row):
        result = []
        names = pieces(row['cell_line'])
        ids = [annotation_value.upper() for annotation_value in pieces(row['cellosaurus_code'])]
        ids = [annotation_value.replace(' ', '_') for annotation_value in ids]
        for cell_accession in ids:
            if cell_accession in self.cells:
                result.append(self.cells[cell_accession])
        if result:
            return result
        for cell_line_name in names:
            candidates = self.cell_candidates(cell_line_name)
            if len(candidates) == 1:
                result.append(self.cells[next(iter(candidates))])
        return result

    #check cell line reference evidence
    def check_cellosaurus(self, row, add):
        name_parts = pieces(row['cell_line'])
        code_parts = [str(annotation_value).strip().upper().replace(' ', '_') for annotation_value in pieces(row['cellosaurus_code'])]
        for cell_accession in code_parts:
            if not re.fullmatch(r'CVCL_[A-Z0-9]+', cell_accession):
                add('CVCL_FORMAT', f'code={cell_accession}', ['cellosaurus_code'])
            elif self.cells and cell_accession not in self.cells:
                add('CVCL_NOT_HUMAN_REFERENCE', f'code={cell_accession}', ['cellosaurus_code'])
        if norm(row['cell_line']) == 'primary tissue':
            return []
        for name in name_parts:
            candidate_ids = self.cell_candidates(name)
            if not candidate_ids:
                add('CVCL_NAME_UNRESOLVED', f'cell_line={name}', ['cell_line'])
            elif len(candidate_ids) > 1:
                add('CVCL_NAME_AMBIGUOUS', f'cell_line={name}; possible={";".join(sorted(candidate_ids)[:12])}', ['cell_line', 'cellosaurus_code'])
        if name_parts and code_parts and self.cells:
            if len(name_parts) != len(code_parts):
                add('CVCL_COMPONENT_COUNT', f'cell_line={row["cell_line"]}; cellosaurus_code={row["cellosaurus_code"]}', ['cell_line', 'cellosaurus_code'])
            elif all(self.cell_candidates(cell_line_name) for cell_line_name in name_parts) and all(cell_accession in self.cells for cell_accession in code_parts):
                edges = defaultdict(set)
                for label_index, cell_line_name in enumerate(name_parts):
                    for code_index, cell_accession in enumerate(code_parts):
                        if cell_accession in self.cell_candidates(cell_line_name):
                            edges[label_index].add(code_index)
                matched = {}

                #find a compatible code assignment
                def visit(label_index, used):
                    for code_index in edges[label_index]:
                        if code_index in used:
                            continue
                        used.add(code_index)
                        if code_index not in matched or visit(matched[code_index], used):
                            matched[code_index] = label_index
                            return True
                    return False

                if sum(bool(visit(label_index, set())) for label_index in range(len(name_parts))) != len(name_parts):
                    add('CVCL_LABEL_CODE_CONFLICT', f'cell_line={row["cell_line"]}; code={row["cellosaurus_code"]}', ['cell_line', 'cellosaurus_code'])
        records = self.chosen_cell_records(row)
        for source_record in records:
            if source_record['problem']:
                add('CVCL_PROBLEMATIC', f'{source_record["id"]}: {source_record["name"]}', ['cell_line', 'cellosaurus_code'])
            if len(records) != 1:
                continue
            sex = sex_core(row['sex'])
            if sex in SEXES and source_record['sexes'] and sex not in source_record['sexes']:
                add('CVCL_SEX', f'{source_record["id"]}: donor sex={";".join(sorted(source_record["sexes"]))}; row sex={sex}', ['cell_line', 'cellosaurus_code', 'sex'])
            donor_age = parse_age(source_record['age'])
            observed_age = parse_age(row['age'])
            if age_conflict(observed_age, donor_age, self.abs_age_difference, self.rel_age_difference):
                add('CVCL_AGE', f'{source_record["id"]}: donor age={source_record["age"]}; row age={row["age"]}', ['cell_line', 'cellosaurus_code', 'age'])
            category = source_record['category']
            if category == 'cancer cell line' and norm(row['is_cancer']) == 'false' and norm(row['disease']) in HEALTHY:
                add('CVCL_CANCER_VS_HEALTHY', f'{source_record["id"]}: category=cancer; row disease=healthy; is_cancer=false', ['cell_line', 'cellosaurus_code', 'disease', 'is_cancer'])
            elif category == 'cancer cell line' and norm(row['is_cancer']) == 'false':
                add('CVCL_CANCER_STATUS', f'{source_record["id"]}: cancer cell line with is_cancer=false', ['cell_line', 'cellosaurus_code', 'is_cancer'])
            elif category != 'cancer cell line' and norm(row['is_cancer']) == 'true':
                add('CVCL_NONCANCER_STATUS', f'{source_record["id"]}: {category}; is_cancer=true', ['cell_line', 'cellosaurus_code', 'is_cancer'])
            disease_identifier = self.doid.resolve(row['disease'])
            cell_did = set().union(*(self.doid.resolve(annotation_value) for annotation_value in source_record['diseases'])) if source_record['diseases'] else set()
            if not disease_identifier:
                disease_identifier = field_ids(row, 'disease', 'do_code', self.doid)
            if disease_identifier and cell_did and self.doid.sets_related(disease_identifier, cell_did) is False:
                add('CVCL_DISEASE_CONTEXT', f'{source_record["id"]}: cell disease={";".join(sorted(source_record["diseases"]))}; annotated={row["disease"]}', ['cell_line', 'cellosaurus_code', 'disease'])
            cell_site_ids = {self.uberon.canonical(annotation_value) for annotation_value in source_record['sites']}
            cell_site_ids.discard(None)
            row_org_ids = field_ids(row, 'organ', 'organ_uberon_code', self.uberon)
            row_site_ids = field_ids(row, 'biopsy_site', 'bs_uberon_code', self.uberon)
            if source_record['category'] != 'cancer cell line' and cell_site_ids and row_org_ids and row_site_ids and self.uberon.sets_related(cell_site_ids, row_site_ids, self.anatomy_key) is True and self.uberon.sets_related(row_org_ids, row_site_ids, self.anatomy_key) is False:
                add('CVCL_NONCANCER_ORGAN_CONTEXT', f'cell={source_record["id"]}; cell site={";".join(sorted(cell_site_ids))}; final organ={row["organ"]}; biopsy_site={row["biopsy_site"]}', ['cell_line', 'cellosaurus_code', 'organ', 'biopsy_site'])
            if source_record['category'] != 'cancer cell line' and norm(row['is_cancer']) == 'false' and disease_identifier and any(self.doid.descendant(annotation_value, self.cancer_root) for annotation_value in disease_identifier):
                add('CVCL_NONCANCER_DISEASE_CONTEXT', f'cell={source_record["id"]}; category={source_record["category"]}; final disease={row["disease"]}', ['cell_line', 'cellosaurus_code', 'disease'])
        return records

    #compare raw and annotated values
    def check_raw(self, row, raw, chosen, add):
        sample_attributes_by_field = raw.get('attrs', {})

        #retrieve raw values with sources
        def field_values(field):
            return [(norm(annotation_value), source) for annotation_value, source in sample_attributes_by_field.get(field, []) if known(annotation_value)]

        raw_sex = {sex_core(annotation_value) for annotation_value, unused_source in field_values('sex') if sex_core(annotation_value) in SEXES}
        final_sex = sex_core(row['sex'])
        if len(raw_sex) == 1 and final_sex in SEXES and final_sex not in raw_sex:
            add('RAW_SEX_CONFLICT', f'RAW={next(iter(raw_sex))}; final={final_sex}', ['sex'], 'sample_metadata_ncbi')
        for raw_age, unused_source in field_values('age'):
            raw_stage = norm(raw_age).strip('*')
            final_stage = norm(row.get('age','')).strip('*')
            final_numeric = parse_age(final_stage)
            if raw_stage in {'fetal','foetal','embryonic','blastocyst','blastocyst stage','prenatal'} and final_numeric is not None and final_numeric > 1:
                add('RAW_AGE_STAGE',f'RAW={raw_stage}; final={row["age"]}',['age'],'sample_raw')
            if final_stage in {'fetal','foetal','embryonic','blastocyst','blastocyst stage','prenatal'} and parse_age(raw_age) is not None and parse_age(raw_age) > 1:
                add('RAW_AGE_STAGE',f'RAW={raw_age}; final={row["age"]}',['age'],'sample_raw')
        raw_ages = [parse_age(annotation_value) for annotation_value, unused_source in field_values('age')]
        raw_ages = [annotation_value for annotation_value in raw_ages if annotation_value is not None]
        final_age = parse_age(row['age'])
        if raw_ages and final_age is not None and all(age_conflict(final_age, annotation_value, self.abs_age_difference, self.rel_age_difference) for annotation_value in raw_ages):
            add('RAW_AGE_CONFLICT', f'RAW={raw_ages[:5]}; final={row["age"]}', ['age'], 'sample_or_direct')
        raw_anat = set().union(*(self.uberon.resolve(annotation_value) for annotation_value, unused_source in field_values('organ'))) if field_values('organ') else set()
        final_anat = field_ids(row, 'organ', 'organ_uberon_code', self.uberon) | field_ids(row, 'biopsy_site', 'bs_uberon_code', self.uberon)
        if raw_anat and final_anat and self.uberon.sets_related(raw_anat, final_anat, self.anatomy_key) is False:
            add('RAW_ANATOMY_CONFLICT', f'RAW={";".join(sorted(annotation_value for annotation_value,unused_source in field_values("organ"))[:5])}; final organ={row["organ"]}; biopsy_site={row["biopsy_site"]}', ['organ', 'biopsy_site'], 'sample_or_direct')
        raw_cell_type_ids = set().union(*(self.cell_ontology.resolve(annotation_value) for annotation_value, unused_source in field_values('cell_type'))) if field_values('cell_type') else set()
        final_ct = field_ids(row, 'cell_type', 'cl_code', self.cell_ontology)
        if raw_cell_type_ids and final_ct and self.cell_ontology.sets_related(raw_cell_type_ids, final_ct) is False:
            add('RAW_CELLTYPE_CONFLICT', f'RAW={";".join(annotation_value for annotation_value,unused_source in field_values("cell_type"))}; final={row["cell_type"]}', ['cell_type'], 'sample_or_direct')
        raw_disease = set().union(*(self.doid.resolve(annotation_value) for annotation_value, unused_source in field_values('disease'))) if field_values('disease') else set()
        for typed_tissue, unused_source in field_values('organ'):
            if not self.uberon.resolve(typed_tissue):
                raw_disease.update(self.doid.resolve(typed_tissue))
        final_disease = field_ids(row, 'disease', 'do_code', self.doid)
        raw_healthy = any(annotation_value in HEALTHY for annotation_value, unused_source in field_values('disease'))
        final_healthy = norm(row['disease']) in HEALTHY
        raw_normal_annotation = any(re.search(r'\b(normal|healthy|control|non[- ]?tumou?r|adjacent)\b', annotation_value) for annotation_value, unused_source in field_values('is_cancer'))
        if raw_disease and final_disease and self.doid.sets_related(raw_disease, final_disease) is False:
            add('RAW_DISEASE_CONFLICT', f'RAW={";".join(annotation_value for annotation_value,unused_source in field_values("disease"))}; final={row["disease"]}', ['disease'], 'sample_or_direct')
        elif raw_healthy and final_disease and not final_healthy and not raw_normal_annotation:
            add('RAW_HEALTHY_DISEASE', f'RAW=healthy; final={row["disease"]}', ['disease'], 'sample_or_direct')
        elif final_healthy and raw_disease and not raw_normal_annotation:
            add('RAW_DISEASE_HEALTHY', f'RAW={";".join(annotation_value for annotation_value,unused_source in field_values("disease"))}; final=healthy', ['disease'], 'sample_or_direct')
        raw_lines = field_values('cell_line')
        final_code = [str(annotation_value).strip().upper().replace(' ', '_') for annotation_value in pieces(row['cellosaurus_code'])]
        if raw_lines and chosen:
            raw_candidate_groups = [self.cell_candidates(annotation_value) for annotation_value, unused_source in raw_lines]
            if raw_candidate_groups and all(raw_candidate_groups):
                all_raw = set().union(*raw_candidate_groups)
                for source_record in chosen:
                    if all(not related_cell_lines(source_record['id'], cell_accession, self.cells) for cell_accession in all_raw):
                        raw_accessions = {annotation_value.upper().replace(' ', '_') for annotation_value, unused_source in raw_lines if re.fullmatch(r'cvcl[ _][a-z0-9]+', annotation_value)}
                        if raw_accessions and all(annotation_value in self.cells and not related_cell_lines(source_record['id'], annotation_value, self.cells) for annotation_value in raw_accessions):
                            add('RAW_CELL_LINE_IDENTITY', f'RAW CVCL accession={";".join(sorted(raw_accessions))}; final={source_record["id"]}', ['cell_line', 'cellosaurus_code'], 'sample_or_direct')
                        else:
                            add('RAW_CELL_LINE_NAME_DISAGREEMENT', f'RAW label={";".join(annotation_value for annotation_value,unused_source in raw_lines)}; final={source_record["id"]}', ['cell_line', 'cellosaurus_code'], 'sample_or_direct')
                    elif any(source_record['id'] != annotation_value and source_record['id'] in self.cells[annotation_value]['parents'] for annotation_value in all_raw if annotation_value in self.cells):
                        add('CVCL_PARENT_CHILD_REVIEW', f'RAW={";".join(annotation_value for annotation_value,unused_source in raw_lines)}; final={source_record["id"]}', ['cell_line', 'cellosaurus_code'])
                if len(chosen) == 1 and final_code:
                    source_record = chosen[0]
                    for annotation_value, unused_source in raw_lines:
                        candidates = self.cell_candidates(annotation_value)
                        if len(candidates) == 1:
                            unambiguous = next(iter(candidates))
                            if source_record['id'] != unambiguous and related_cell_lines(source_record['id'], unambiguous, self.cells) and unambiguous in self.cells[source_record['id']]['parents']:
                                add('CVCL_UNSUPPORTED_SUBCLONE', f'RAW={annotation_value} ({unambiguous}); final={source_record["id"]}', ['cell_line', 'cellosaurus_code'], 'sample_or_direct')
            else:
                add('RAW_CELL_LINE_UNRESOLVED', ';'.join(annotation_value for annotation_value, unused_source in raw_lines), ['cell_line'])
        if chosen and len(chosen) == 1 and raw_lines:
            source_record = chosen[0]
            if raw_sex and source_record['sexes'] and not (raw_sex & source_record['sexes']):
                add('CVCL_RAW_DONOR_SEX', f'{source_record["id"]}: Cellosaurus={";".join(source_record["sexes"])}; RAW={";".join(raw_sex)}', ['cell_line', 'cellosaurus_code', 'sex'], 'sample_or_direct')
            cell_diseases = set().union(*(self.doid.resolve(annotation_value) for annotation_value in source_record['diseases'])) if source_record['diseases'] else set()
            raw_disease_conflict = bool(cell_diseases and raw_disease and self.doid.sets_related(cell_diseases, raw_disease) is False)
            if raw_disease_conflict:
                add('CVCL_RAW_DISEASE', f'{source_record["id"]}: Cellosaurus={";".join(sorted(source_record["diseases"]))}; RAW={";".join(annotation_value for annotation_value,unused_source in field_values("disease"))}', ['cell_line', 'cellosaurus_code', 'disease'], 'sample_or_direct')
            candidate_union = set().union(*(self.cell_candidates(annotation_value) for annotation_value, unused_source in raw_lines))
            if len(candidate_union) > 1 and source_record['id'] in candidate_union and raw_sex and raw_disease:
                alternatives = []
                for other in candidate_union - {source_record['id']}:
                    alternative_record = self.cells[other]
                    alt_diseases = set().union(*(self.doid.resolve(annotation_value) for annotation_value in alternative_record['diseases'])) if alternative_record['diseases'] else set()
                    if alternative_record['sexes'] & raw_sex and alt_diseases and self.doid.sets_related(alt_diseases, raw_disease) is True:
                        alternatives.append(other)
                if alternatives and source_record['sexes'] and not (source_record['sexes'] & raw_sex) and raw_disease_conflict:
                    add('CVCL_RAW_AMBIGUITY_DISAMBIGUATED', f'chosen={source_record["id"]}; RAW-supported alternatives={";".join(sorted(alternatives))}', ['cell_line', 'cellosaurus_code', 'disease', 'sex'], 'sample_or_direct')
            raw_type_ids = raw_cell_type_ids
            if len(candidate_union) > 1 and source_record['id'] in candidate_union and raw_type_ids:
                alternatives_types = []
                for alt_id in candidate_union - {source_record['id']}:
                    alt_record = self.cells[alt_id]
                    alt_type_ids = {self.cell_ontology.canonical(annotation_value) for annotation_value in alt_record['celltypes']}
                    alt_type_ids.discard(None)
                    if alt_type_ids and self.cell_ontology.sets_related(raw_type_ids, alt_type_ids) is True:
                        alternatives_types.append(alt_id)
                assigned_types = {self.cell_ontology.canonical(annotation_value) for annotation_value in source_record['celltypes']}
                assigned_types.discard(None)
                assigned_incompatible = bool(assigned_types and self.cell_ontology.sets_related(raw_type_ids, assigned_types) is False)
                if alternatives_types and (assigned_incompatible or (source_record['category'] == 'cancer cell line' and all(self.cells[annotation_value]['category'] != 'cancer cell line' for annotation_value in alternatives_types))):
                    add('CVCL_RAW_CELLTYPE_DISAMBIGUATION', f'chosen={source_record["id"]}; RAW cell type={";".join(annotation_value for annotation_value,unused_source in field_values("cell_type"))}; alternate={";".join(sorted(alternatives_types))}', ['cell_line', 'cellosaurus_code', 'cell_type'], 'sample_or_direct')
        for field_name in ('study_accession', 'instrument_platform', 'base_count', 'library_strategy'):
            raw_field_value = norm(raw.get(field_name, ''))
            reported_field_value = norm(row.get(field_name, ''))
            if raw_field_value not in UNKNOWN and reported_field_value not in UNKNOWN and raw_field_value != reported_field_value:
                add('RAW_TECHNICAL_DIFFERENCE', f'{field_name} RAW={raw_field_value} final={reported_field_value}', [field_name])


#validate scoring rule definitions
def validate_rules(rules):
    allowed = {None, 1, 2, 3, 4}
    if any(rule_entry['score_cap'] not in allowed for rule_entry in rules['rules']):
        raise ValueError('Each rule score_cap must be null or integer 1, 2, 3, 4')
    ids = [rule_entry['id'] for rule_entry in rules['rules']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate rule IDs')
    source = Path(__file__).read_text(encoding='utf-8')
    used = set(re.findall(r"add\('([A-Z0-9_]+)'", source))
    used.update({'CVCL_ALTERNATIVE_STRONG','CVCL_ALTERNATIVE_SUPPORTED','RAW_ORGAN_PROVEN','EVIDENCE_NOT_CORROBORATED'})
    missed = used - set(ids)
    if missed:
        raise ValueError('Rules referenced by script but not in JSON: ' + repr(sorted(missed)))
    extra = set(ids) - used
    if extra:
        raise ValueError('Rules present in JSON but not used: ' + repr(sorted(extra)))
    aggregate = rules['row_aggregation']
    if set(aggregate['biological_dimensions']) | set(aggregate['currently_not_scorable_biological_fields']) != set(BIO_FIELDS):
        raise ValueError('Missing biological dimensions in aggregation and unscored list')
    if set(aggregate['biological_dimensions']) & set(aggregate['currently_not_scorable_biological_fields']):
        raise ValueError('Overlap in scored and non-scored biological dimensions')
    if set(aggregate['code_to_dimension'].values()) != {'organ','biopsy_site','cell_type','cell_line','disease'}:
        raise ValueError('Invalid ontology code ownership mapping')
    required = {'score_1','score_2','score_3','score_4','score_5'}
    if set(aggregate.get('criteria', {})) != required:
        raise ValueError('Missing explicit row decision criteria')
    if not (0.0 < rules['semantic_checks']['cosine_below'] < 1.0):
        raise ValueError('Invalid semantic cosine threshold')


#audit controlled vocabulary values
def audit_closed_schema(input_path, configuration, chunk_size, allow_drift=False):
    closed = configuration['closed_vocabularies']
    #count observed controlled vocabulary values
    counts = {closed_field: Counter() for closed_field in closed}
    with pandas.read_csv(input_path, dtype=str, keep_default_na=False, chunksize=max(10000, chunk_size), usecols=list(closed)) as reader:
        for block in reader:
            for column in closed:
                counts[column].update(block[column].map(norm).value_counts(dropna=False).to_dict())
    unexpected = {closed_field: {name: count for name, count in field_values.items() if name not in set(closed[closed_field]) | UNKNOWN and not (closed_field == 'sex' and inferred_sex(name))} for closed_field, field_values in counts.items()}
    if any(unexpected.values()) and not allow_drift:
        raise ValueError('Closed vocabulary mismatch. Unexpected values: '+json.dumps(unexpected,ensure_ascii=False)[:2500]+'. Revise the JSON or use --allow-schema-drift for diagnostics only.')


#export scored metadata formats
def export_formats(csv_path, chunk_size=10000):
    import pyarrow as arrow
    import pyarrow.parquet as parquet
    import xlsxwriter
    from contextlib import ExitStack

    with ExitStack() as files:
        tsv = files.enter_context(csv_path.with_suffix(".tsv").open("w", encoding="utf-8", newline=""))
        json_lines = files.enter_context(csv_path.with_suffix(".json").open("w", encoding="utf-8", newline=""))
        workbook = files.enter_context(xlsxwriter.Workbook(csv_path.with_suffix(".xlsx"), {"constant_memory": True, "strings_to_formulas": False, "strings_to_urls": False, "use_zip64": True, "tmpdir": str(csv_path.parent)}))
        parquet_file = None
        sheet_number = 0
        excel_row = 0
        #write each batch across formats
        for chunk in pandas.read_csv(csv_path, dtype=str, keep_default_na=False, chunksize=chunk_size):
            table = arrow.Table.from_pandas(chunk, preserve_index=False)
            if parquet_file is None:
                parquet_file = files.enter_context(parquet.ParquetWriter(csv_path.with_suffix(".parquet"), table.schema))
                feather_file = files.enter_context(arrow.OSFile(str(csv_path.with_suffix(".feather")), "wb"))
                feather_writer = files.enter_context(arrow.ipc.new_file(feather_file, table.schema))
            parquet_file.write_table(table)
            feather_writer.write_table(table)
            chunk.to_csv(tsv, sep="\t", index=False, header=sheet_number == 0)
            chunk.to_json(json_lines, orient="records", lines=True, force_ascii=False)
            for record in chunk.itertuples(index=False, name=None):
                if excel_row == 0 or excel_row == 1048576:
                    sheet_number += 1
                    sheet = workbook.add_worksheet(f"Metadata_{sheet_number}")
                    sheet.write_row(0, 0, chunk.columns.tolist())
                    excel_row = 1
                if sheet.write_row(excel_row, 0, record) != 0:
                    raise ValueError(f"Row {record[0]} exceeds the XLSX format limits")
                excel_row += 1


#score metadata in batches
def score_metadata(arguments, path_output):
    path_input = Path(arguments.input)
    cache = Path(arguments.cache)
    if not path_input.is_file():
        raise FileNotFoundError(str(path_input))
    cache.mkdir(parents=True, exist_ok=True)
    path_output.parent.mkdir(parents=True, exist_ok=True)
    rules_path = Path(arguments.rules)
    config = json.loads(rules_path.read_text(encoding='utf-8'))
    validate_rules(config)
    if not arguments.skip_schema_audit:
        audit_closed_schema(path_input, config, arguments.chunk_size, arguments.allow_schema_drift)
    reference_paths = {}
    for key in REFERENCES:
        local = getattr(arguments, key, '')
        default_file = cache / (key + ('.txt' if key == 'cellosaurus' else ('.owl' if key == 'doid_owl' else '.obo')))
        try:
            reference_paths[key] = Path(local) if local else obtain(REFERENCES[key], default_file, not arguments.no_download)
        except Exception as exc:
            if key not in ('hancestro','doid_owl'):
                raise
            print(f'Optional ancestry ontology not available: {exc}', flush=True)
            reference_paths[key] = None
        if reference_paths[key] is not None and not reference_paths[key].exists():
            raise FileNotFoundError(str(reference_paths[key]))
    if any(reference_paths[reference_name] is None for reference_name in ('uberon','doid','cl','cellosaurus')):
        raise RuntimeError('All official ontology and Cellosaurus files are required; specify --uberon, --doid, --cl, --cellosaurus or allow downloads')
    print('Loading ontologies', flush=True)
    uberon = Ontology(reference_paths['uberon'], 'UBERON')
    doid = Ontology(reference_paths['doid'], 'DOID')
    cell_ontology = Ontology(reference_paths['cl'], 'CL')
    owl_sites = load_disease_locations_from_owl(reference_paths.get('doid_owl'), doid) if reference_paths.get('doid_owl') else 0
    print(f'Imported {owl_sites} disease-anatomy OWL axioms', flush=True)
    print('Loading Cellosaurus', flush=True)
    cell_reference = read_cellosaurus(reference_paths['cellosaurus']) if reference_paths['cellosaurus'] else ({}, {})
    cells = cell_reference[0]
    cell_aliases = cell_reference[1]
    hancestro = Ontology(reference_paths['hancestro'], 'HANCESTRO')
    print(f'Loaded UBERON={len(uberon.names)} DOID={len(doid.names)} CL={len(cell_ontology.names)} CVCL={len(cells)}', flush=True)
    if any(len(annotation_value.names) == 0 for annotation_value in (uberon, doid, cell_ontology)):
        raise RuntimeError('At least one required ontology was empty')
    if not arguments.allow_small_references and (len(uberon.names) < 10000 or len(doid.names) < 5000 or len(cell_ontology.names) < 1000 or len(cells) < 50000):
        raise RuntimeError('Incomplete reference: UBERON, DOID, CL and human Cellosaurus must contain production-size releases. Use --allow-small-references only for testing.')
    print('Preparing RAW index', flush=True)
    raw_index_result = build_raw_db(arguments.raw, cache / 'raw_index.sqlite', arguments.force_raw_index)
    raw_connection = raw_index_result[0]
    raw_info = raw_index_result[1]
    if raw_connection is None:
        raise FileNotFoundError('RAW SRA metadata files were not found. Supply both files using --raw path_800k.gz path_200k.gz')
    if not arguments.allow_partial_raw and len(raw_info['sources']) != len(arguments.raw):
        raise FileNotFoundError('At least one specified RAW source is missing. Use --allow-partial-raw only for diagnostic runs.')
    scorer = Scorer(rules_path, uberon, doid, cell_ontology, cells, cell_aliases, hancestro)
    if arguments.semantic_model:
        from sentence_transformers import SentenceTransformer
        scorer.semantic = SentenceTransformer(arguments.semantic_model, device=arguments.semantic_device, **({'revision':arguments.semantic_revision} if arguments.semantic_revision else {}))
    if path_input.resolve() == path_output.resolve():
        raise ValueError('Input and output must differ')
    results_count = Counter()
    total = 0
    written_output = False
    original_fields = list(FIELDS)
    annotated = list(BIO_FIELDS) + list(config['row_aggregation']['code_to_dimension'])
    for chunk in pandas.read_csv(path_input, dtype=str, keep_default_na=False, chunksize=arguments.chunk_size):
        #limit processing to requested runs
        if arguments.limit and total >= arguments.limit:
            break
        if arguments.limit:
            chunk = chunk.iloc[:max(arguments.limit-total,0)]
        for field in original_fields:
            if field not in chunk.columns:
                raise ValueError('Required column missing: '+field)
        rows = chunk.to_dict('records')
        run_accessions = [row['run_accession'] for row in rows]
        raw_records_by_run = load_raw_batch(raw_connection, run_accessions)
        scorer.prepare_semantic(rows)
        results = []
        row_scores = []
        row_flags = []

        #score each run using available evidence
        for row in rows:
            result = scorer.score(row, raw_records_by_run.get(row['run_accession']))
            results.append(result)
            row_score = str(result['row_score']) if result['row_score'] is not None else 'NaN'
            results_count[row_score] += 1
            row_scores.append(row_score)

            #keep flags in scoring order
            flags = []
            for flag in result['flags']:
                prefix = 'CHECK:' if flag['score_cap'] is not None else 'INFO:'
                fields = ','.join(flag['fields'])
                flags.append(prefix + flag['rule_id'] + '(' + fields + ')')
            row_flags.append(';'.join(flags))

        scored_metadata = chunk.copy()
        #collect one column per scored field
        for field in annotated:
            field_scores = []
            for result in results:
                field_score = result['fields'].get(field)
                field_scores.append(str(field_score) if field_score is not None else 'NaN')
            scored_metadata['conf_' + field + '_1_5'] = field_scores
        scored_metadata['row_confidence_1_5'] = row_scores
        scored_metadata['confidence_flags'] = row_flags
        scored_metadata.to_csv(path_output, mode='a' if written_output else 'w', header=not written_output, index=False, na_rep='NaN')
        written_output = True
        total += len(chunk)
        print(f'Processed {total:,} runs | row scores={dict(sorted(results_count.items()))} | RAW matched={scorer.raw_found:,}',flush=True)
    if raw_connection is not None:
        raw_connection.close()
    if scorer.raw_found != total and not arguments.allow_partial_raw:
        raise RuntimeError(f'RAW coverage incomplete: {scorer.raw_found}/{total}')

#write completed scoring outputs
def main():
    arguments = make_args()
    output = Path(arguments.output)
    if output.suffix.lower() != ".csv" or output.resolve() == Path(arguments.input).resolve():
        raise ValueError("--output must be a CSV distinct from the normalized input")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        scored_csv = Path(temporary) / output.name
        score_metadata(arguments, scored_csv)
        export_formats(scored_csv, arguments.chunk_size)
        for path in Path(temporary).iterdir():
            os.replace(path, output.parent / path.name)


##########################################################################################
# MAIN

if __name__ == "__main__":
    main()
