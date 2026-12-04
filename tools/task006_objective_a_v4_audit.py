"""Independent standard-library audit for the Objective A v4 parity corpus."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import string

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/task006-objective-a-v4"
OUTPUT = ROOT / "tools/fixtures/task006-objective-a-v4-audit.json"
SPLITS = ("train", "validation", "test")
FAMILIES = ("parity",)
THRESHOLD = 0.82
TEMPLATE_SPLITS = {
    "train": {0, 1, 2, 3},
    "validation": {4, 5},
    "test": {6, 7},
}
SPLIT_SEED = "task006-objective-a-v4-length-balanced-sha256-group-252900"
SELECTION_SEED = "task006-objective-a-v4-position-proxy-balanced-select-2600"
TAG_POOLS = {
    "letter": tuple(string.ascii_lowercase),
    "digit": tuple(string.digits),
    "punctuation": tuple(char for char in string.punctuation if char not in "=:->"),
}
TEMPLATES = {
    "parity": (
        "parity2({n}) case {tag}={label}",
        "parity2:{n} case {tag}={label}",
        "parity2 {n} case {tag}={label}",
        "parity2[{n}] case {tag}={label}",
        "parity({n}) id {tag}={label}",
        "parity-case[{n}] id {tag}={label}",
        "P=parity2({n}) case {tag}={label}",
        "parity2 n={n} case {tag}={label}",
    ),
}
TEMPLATE_LENGTH_QUOTAS = {
    "train": {
        0: {1: 1, 2: 2, 3: 2},
        1: {1: 0, 2: 3, 3: 2},
        2: {1: 0, 2: 3, 3: 2},
        3: {1: 0, 2: 3, 3: 2},
    },
    "validation": {
        4: {1: 1, 2: 1, 3: 1},
        5: {1: 1, 2: 1, 3: 1},
    },
    "test": {
        6: {1: 1, 2: 1, 3: 1},
        7: {1: 1, 2: 1, 3: 1},
    },
}
VALIDATION_CLASS_LENGTH_QUOTAS = {
    4: {"even": {1: 1, 2: 1, 3: 1}, "odd": {1: 0, 2: 1, 3: 2}},
    5: {"even": {1: 0, 2: 1, 3: 2}, "odd": {1: 1, 2: 1, 3: 1}},
}
TRAIN_LENGTH_ORDER = {
    0: {"even": (1, 2, 2, 3, 3), "odd": (1, 2, 2, 3, 3)},
    1: {"even": (2, 3, 2, 2, 3), "odd": (2, 3, 2, 2, 3)},
    2: {"even": (3, 3, 2, 2, 2), "odd": (3, 3, 2, 2, 2)},
    3: {"even": (3, 3, 2, 2, 2), "odd": (3, 3, 2, 2, 2)},
}
TRAIN_PREFIX_THREE_DIGIT_SLOTS = {
    "even": {2: (True, True), 4: (True, False), 5: (False, True), 6: (False, False)},
    "odd": {2: (True, True), 4: (True, False), 6: (False, True), 7: (False, False)},
}
VALIDATION_TWO_DIGIT_FEATURES = {
    "even": ((1, False), (0, True)),
    "odd": ((0, False), (1, True)),
}
VALIDATION_THREE_DIGIT_NUMBERS_BY_TEMPLATE = {
    4: {"even": (116,), "odd": (113, 155)},
    5: {"even": (194, 202), "odd": (203,)},
}
VALIDATION_COLLISION_TAG_CATEGORIES = {4: "digit", 5: "punctuation"}
VALIDATION_COLLISION_NUMBERS_BY_TEMPLATE = {4: frozenset((113, 116)), 5: frozenset((202, 203))}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def canonical(row):
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def normalized(text):
    return " ".join(text.casefold().split())


def trigrams(text):
    value = normalized(text)
    return {value[index : index + 3] for index in range(max(1, len(value) - 2))}


def jaccard(left, right):
    a, b = trigrams(left), trigrams(right)
    return len(a & b) / max(1, len(a | b))


def template_relation(left, right):
    if left["family"] != right["family"]:
        return "cross_family"
    if left["template_index"] != right["template_index"]:
        return "same_family_different_template"
    return "same_family_same_template"


def check_template_relation_oracle():
    base = {"family": "parity", "template_index": 0}
    if template_relation(base, {"family": "parity", "template_index": 0}) != "same_family_same_template":
        raise ValueError("template relation oracle failed for same-template pair")
    if template_relation(base, {"family": "parity", "template_index": 1}) != "same_family_different_template":
        raise ValueError("template relation oracle failed for different-template pair")
    if template_relation(base, {"family": "comparison", "template_index": 0}) != "cross_family":
        raise ValueError("template relation oracle failed for cross-family pair")


def input_group_id(family, inputs):
    group = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("ascii")
    return sha(b"XYNOOS-TASK-INPUT-GROUP-V1\0" + family.encode("ascii") + b"\0" + group)


def digit_root_parity(number):
    root = 0 if number == 0 else (number - 1) % 9 + 1
    return root % 2


def class_length_quota(split, template_index, target, digit_length):
    if split == "validation":
        return VALIDATION_CLASS_LENGTH_QUOTAS[template_index][target][digit_length]
    return TEMPLATE_LENGTH_QUOTAS[split][template_index][digit_length]


def selected_train_candidates(ranked, digit_length, target, count):
    target_parity = int(target == "odd")
    if digit_length == 2:
        matching = [item for item in ranked if digit_root_parity(item[2]) == target_parity]
        mismatching = [item for item in ranked if digit_root_parity(item[2]) != target_parity]
        if count < 3 or not matching or not mismatching:
            raise ValueError("training prefix lacks its two-digit digital-root control")
        ordered = [matching[0], None, mismatching[0]]
        selected = {matching[0][1], mismatching[0][1]}
        remainder = [item for item in ranked if item[1] not in selected]
        for index in range(count):
            if index >= len(ordered):
                ordered.append(None)
            if ordered[index] is None:
                ordered[index] = remainder.pop(0)
        return ordered[:count]
    if digit_length != 3:
        return ranked[:count]
    cells = {}
    for item in ranked:
        number = item[2]
        feature = ((number // 10) % 10 % 2 == target_parity, digit_root_parity(number) == target_parity)
        cells.setdefault(feature, []).append(item)
    slots = [None] * count
    selected = set()
    for index, feature in TRAIN_PREFIX_THREE_DIGIT_SLOTS[target].items():
        if not cells.get(feature):
            raise ValueError("training prefix lacks its three-digit feature control")
        slots[index] = cells[feature][0]
        selected.add(cells[feature][0][1])
    remainder = iter(item for item in ranked if item[1] not in selected)
    for index, item in enumerate(slots):
        if item is None:
            slots[index] = next(remainder)
    return slots


def selected_validation_candidates(ranked, digit_length, target, count):
    if digit_length == 1:
        return ranked[:count]
    if digit_length == 3:
        by_number = {item[2]: item for item in ranked}
        chosen = []
        for template_index in sorted(TEMPLATE_SPLITS["validation"]):
            for number in VALIDATION_THREE_DIGIT_NUMBERS_BY_TEMPLATE[template_index][target]:
                item = by_number.get(number)
                if item is None:
                    raise ValueError("required prefix-collision input is outside validation")
                chosen.append(item)
        if len(chosen) != count:
            raise ValueError("validation prefix-collision inputs disagree with their class quota")
        return chosen
    target_parity = int(target == "odd")
    cells = {}
    for item in ranked:
        number = item[2]
        feature = (int(str(number)[0]) % 2, digit_root_parity(number) == target_parity)
        cells.setdefault(feature, []).append(item)
    features = VALIDATION_TWO_DIGIT_FEATURES[target]
    chosen = []
    for feature in features:
        if not cells.get(feature):
            raise ValueError("validation lacks an independently specified shortcut stratum")
        chosen.append(cells[feature][0])
    if len(chosen) != count:
        raise ValueError("validation shortcut strata disagree with their frozen class quota")
    return chosen


def expected_stratified_assignments():
    strata = {}
    for number in range(256):
        target = "even" if number % 2 == 0 else "odd"
        digit_length = len(str(number))
        group_id = input_group_id("parity", {"integer": number})
        split_digest = hashlib.sha256(
            f"1\0{SPLIT_SEED}\0{group_id}".encode("ascii")
        ).digest()
        prefix = int.from_bytes(split_digest[:8], "big")
        if prefix * 100 < 80 * 2**64:
            split = "train"
        elif prefix * 100 < 90 * 2**64:
            split = "validation"
        else:
            split = "test"
        rank = hashlib.sha256(
            b"XYNOOS-TASK-STRATIFIED-SELECT-V2\0"
            + SELECTION_SEED.encode("ascii")
            + b"\0"
            + bytes.fromhex(group_id)
        ).digest()
        strata.setdefault((digit_length, target, split), []).append((rank, group_id, number))

    expected = {}
    for digit_length in (1, 2, 3):
        for target in ("even", "odd"):
            for split in SPLITS:
                ranked = sorted(strata.get((digit_length, target, split), []))
                total_quota = sum(
                    class_length_quota(split, template_index, target, digit_length)
                    for template_index in sorted(TEMPLATE_SPLITS[split])
                )
                if split == "train":
                    ranked = selected_train_candidates(ranked, digit_length, target, total_quota)
                elif split == "validation":
                    ranked = selected_validation_candidates(ranked, digit_length, target, total_quota)
                else:
                    ranked = ranked[:total_quota]
                cursor = 0
                for template_index in sorted(TEMPLATE_SPLITS[split]):
                    count = class_length_quota(split, template_index, target, digit_length)
                    chosen = ranked[cursor : cursor + count]
                    if len(chosen) != count:
                        raise ValueError("stratified split quotas exceed a deterministic split")
                    for _, group_id, _ in chosen:
                        expected[group_id] = (split, template_index)
                    cursor += count
    return expected


def tag_category_quotas(split, template_index):
    if split == "train" and template_index == 3:
        return {"letter": 3, "digit": 0, "punctuation": 2}
    if split == "train":
        return {"letter": 2, "digit": 1, "punctuation": 2}
    if template_index in {4, 6}:
        return {"letter": 1, "digit": 1, "punctuation": 1}
    return {"letter": 1, "digit": 0, "punctuation": 2}


def expected_tag_assignments(examples):
    rows_by_class_template = {}
    for task in examples:
        group_id = input_group_id(task["family"], task["inputs"])
        key = (task["split"], task["template_index"], task["target"])
        rows_by_class_template.setdefault(key, []).append((group_id, task))

    category_by_group = {}
    for (split, template_index, _), rows in rows_by_class_template.items():
        quotas = tag_category_quotas(split, template_index)
        if split == "train":
            prefix_categories = ["letter", "punctuation"] if template_index == 3 else ["letter", "digit"]
            ordered = sorted(rows, key=lambda item: item[1]["document_id"])
            fixed_prefix = ordered[:2]
            if len(fixed_prefix) != len(prefix_categories):
                raise ValueError("v4 training tag prefix does not contain two rows")
            for (group_id, _), category in zip(fixed_prefix, prefix_categories):
                category_by_group[group_id] = category
                quotas[category] -= 1
            rows = [item for item in rows if item not in fixed_prefix]
        elif split == "validation":
            collision_numbers = VALIDATION_COLLISION_NUMBERS_BY_TEMPLATE[template_index]
            fixed_collisions = [
                item for item in rows
                if item[1]["inputs"]["integer"] in collision_numbers
            ]
            category = VALIDATION_COLLISION_TAG_CATEGORIES[template_index]
            for group_id, _ in fixed_collisions:
                category_by_group[group_id] = category
                quotas[category] -= 1
            rows = [item for item in rows if item not in fixed_collisions]
        ranked = sorted(
            rows,
            key=lambda item: (
                hashlib.sha256(
                    b"XYNOOS-TASK-TAG-CATEGORY-V1\0" + bytes.fromhex(item[0])
                ).digest(),
                item[0],
            ),
        )
        if sum(quotas.values()) != len(ranked):
            raise ValueError("v4 tag category quota does not match its prompt class size")
        cursor = 0
        for category in ("letter", "digit", "punctuation"):
            for group_id, _ in ranked[cursor : cursor + quotas[category]]:
                category_by_group[group_id] = category
            cursor += quotas[category]

    tag_by_group = {}
    for category, available_tags in TAG_POOLS.items():
        ranked_rows = sorted(
            (group_id for group_id, value in category_by_group.items() if value == category),
            key=lambda group_id: (
                hashlib.sha256(
                    b"XYNOOS-TASK-TAG-PERMUTATION-V1\0" + bytes.fromhex(group_id)
                ).digest(),
                group_id,
            ),
        )
        ranked_tags = sorted(
            available_tags,
            key=lambda tag: (
                hashlib.sha256(
                    b"XYNOOS-TASK-TAG-VALUE-V1\0" + tag.encode("ascii")
                ).digest(),
                tag,
            ),
        )
        if len(ranked_rows) != len(ranked_tags):
            raise ValueError(f"v4 {category} tag pool size does not match selected rows")
        tag_by_group.update(zip(ranked_rows, ranked_tags))
    return tag_by_group, category_by_group


def tag_category(tag):
    for category, tags in TAG_POOLS.items():
        if tag in tags:
            return category
    return None


def lookup_max_accuracy(rows, feature):
    """Maximum validation accuracy of a deterministic feature-only lookup."""
    counts = {}
    for task in rows:
        key = feature(task)
        counts.setdefault(key, Counter())[task["target"]] += 1
    return sum(max(bucket.values()) for bucket in counts.values())


def replace_pair(tokens, pair, new_id):
    result = []
    index = 0
    while index < len(tokens):
        if tuple(tokens[index : index + 2]) == pair:
            result.append(new_id)
            index += 2
        else:
            result.append(tokens[index])
            index += 1
    return result


def train_merges(documents, requested):
    rows = [list(document) for document in documents]
    merges = []
    expansions = {index: bytes([index]) for index in range(256)}
    while len(merges) < requested:
        counts = Counter(pair for row in rows for pair in zip(row, row[1:]))
        if not counts or max(counts.values()) < 2:
            break
        pair = min(counts, key=lambda item: (-counts[item], item))
        new_id = 260 + len(merges)
        expansion = expansions[pair[0]] + expansions[pair[1]]
        expansions[new_id] = expansion
        merges.append((pair[0], pair[1], expansion.hex()))
        rows = [replace_pair(row, pair, new_id) for row in rows]
    return merges


def encode(data, merges):
    ordered = {(left, right): rank for rank, (left, right, _) in enumerate(merges)}
    tokens = list(data)
    while True:
        available = set(zip(tokens, tokens[1:])) & ordered.keys()
        if not available:
            return tokens
        pair = min(available, key=ordered.__getitem__)
        tokens = replace_pair(tokens, pair, 260 + ordered[pair])


def token_expansions(merges):
    expansions = {index: bytes([index]) for index in range(256)}
    for index, (left, right, expansion_hex) in enumerate(merges):
        token_id = 260 + index
        expansion = bytes.fromhex(expansion_hex)
        if expansion != expansions[left] + expansions[right]:
            raise ValueError(f"invalid BPE expansion for token {token_id}")
        expansions[token_id] = expansion
    return expansions


def byte_boundary_token_index(tokens, byte_offset, expansions):
    """Return an exclusive token index only when a byte offset is a true BPE boundary."""
    if byte_offset < 0:
        return None
    consumed = 0
    if byte_offset == 0:
        return 0
    for index, token in enumerate(tokens, 1):
        consumed += len(expansions[token])
        if consumed == byte_offset:
            return index
        if consumed > byte_offset:
            return None
    return None


def serialize_artifact(merges):
    specials = [(256, "BOS", "<|bos|>"), (257, "EOS", "<|eos|>"),
                (258, "PAD", "<|pad|>"), (259, "DOC_SEP", "<|doc_sep|>")]
    lines = ["XYNOOS-TOKENIZER\t1", "algorithm\tbyte-bpe-v1",
             f"vocab_size\t{260 + len(merges)}"]
    lines.extend(f"special\t{token_id}\t{name}\t{text}" for token_id, name, text in specials)
    lines.extend(
        f"merge\t{index}\t{left}\t{right}\t{260 + index}\t{expansion}"
        for index, (left, right, expansion) in enumerate(merges)
    )
    body = ("\n".join(lines) + "\n").encode("ascii")
    return body + b"sha256\t" + sha(body).encode("ascii") + b"\n"


def check_boundary_oracle():
    expansions = {97: b"a", 98: b"b", 260: b"ab"}
    tokens = [260, 97]
    if byte_boundary_token_index(tokens, 0, expansions) != 0:
        raise ValueError("BPE boundary oracle failed at the start")
    if byte_boundary_token_index(tokens, 1, expansions) is not None:
        raise ValueError("BPE boundary oracle accepted an interior byte offset")
    if byte_boundary_token_index(tokens, 2, expansions) != 1:
        raise ValueError("BPE boundary oracle failed at a merged-token end")
    if byte_boundary_token_index(tokens, 3, expansions) != 2:
        raise ValueError("BPE boundary oracle failed at the payload end")


def build():
    check_boundary_oracle()
    check_template_relation_oracle()
    manifest_bytes = (DATASET / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["group_key_policy"] != "task-input-sha256":
        raise ValueError("v4 must split on semantic task-input groups")
    if manifest["split_algorithm"] != "sha256-group":
        raise ValueError("v4 must preserve the native SHA-256 group split validator")
    if manifest["split_seed"] != SPLIT_SEED:
        raise ValueError("v4 must use its separately versioned split seed")
    if manifest.get("dataset_version") != "4":
        raise ValueError("v4 positional-shortcut control must use dataset version 4")
    source_bytes = (DATASET / "sources.jsonl").read_bytes()
    document_bytes = (DATASET / "documents.jsonl").read_bytes()
    source_lines = source_bytes.splitlines(keepends=True)
    document_lines = document_bytes.splitlines(keepends=True)
    sources = [json.loads(line) for line in source_lines]
    documents = [json.loads(line) for line in document_lines]
    index_bytes = (DATASET / "task-index.json").read_bytes()
    index = json.loads(index_bytes)

    if len(source_lines) != 1 or len(sources) != 1:
        raise ValueError("expected exactly one canonical project-authored source record")
    if sha(source_bytes) != manifest["sources_sha256"]:
        raise ValueError("source registry digest mismatch")
    if sha(document_bytes) != manifest["documents_sha256"]:
        raise ValueError("document registry digest mismatch")
    identity = sha(
        b"XYNOOS-DATASET-V1\0"
        + len(source_bytes).to_bytes(8, "big")
        + source_bytes
        + len(document_bytes).to_bytes(8, "big")
        + document_bytes
    )
    if identity != manifest["dataset_id"] or identity != index["dataset_id"]:
        raise ValueError("dataset identity mismatch")
    if sha(manifest_bytes) != index["dataset_manifest_sha256"]:
        raise ValueError("manifest digest mismatch")
    if manifest["record_count"] != len(documents):
        raise ValueError("record count mismatch")
    document_ids = [row["document_id"] for row in documents]
    if len(set(document_ids)) != len(document_ids):
        raise ValueError("document registry contains duplicate IDs")
    if document_ids != sorted(document_ids):
        raise ValueError("document registry order is not stable")

    source = sources[0]
    payloads = {}
    normalized_seen = {}
    exact_duplicates = []
    cross_near_duplicates = []
    near_duplicate_classes = Counter()
    length_counts = Counter()
    all_pairs = []
    examples = index.get("examples")
    if not isinstance(examples, list) or len(examples) != len(documents):
        raise ValueError("task index row count does not exactly match document records")
    example_ids = [row.get("document_id") for row in examples]
    if len(set(example_ids)) != len(example_ids):
        raise ValueError("task index contains duplicate document IDs")
    families = {row["document_id"]: row for row in examples}
    if set(families) != set(document_ids):
        raise ValueError("task index does not exactly cover document records")
    group_ids = [
        input_group_id(families[row["document_id"]]["family"], families[row["document_id"]]["inputs"])
        for row in documents
    ]
    if len(set(group_ids)) != len(group_ids):
        raise ValueError("v4 rows must use unique canonical task-input groups")
    expected_assignments = expected_stratified_assignments()
    if set(group_ids) != set(expected_assignments):
        raise ValueError("selected task inputs do not exactly match the deterministic split quotas")
    expected_tags, expected_tag_categories = expected_tag_assignments(examples)
    if set(expected_tags) != set(group_ids):
        raise ValueError("deterministic tag assignment does not exactly cover selected inputs")
    observed_tags = [task.get("tag") for task in examples]
    if any(not isinstance(tag, str) or len(tag) != 1 for tag in observed_tags):
        raise ValueError("every v4 tag must be one printable character")
    if len(set(observed_tags)) != len(observed_tags):
        raise ValueError("v4 tags must be unique across task inputs")
    if len({tag.casefold() for tag in observed_tags}) != len(observed_tags):
        raise ValueError("v4 tags must be unique under case folding")

    for row in documents:
        path = DATASET / row["payload_path"]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"unsafe or missing payload {row['payload_path']}")
        data = path.read_bytes()
        text = data.decode("utf-8")
        if len(data) != row["byte_length"] or sha(data) != row["content_sha256"]:
            raise ValueError(f"payload integrity mismatch: {row['document_id']}")
        task = families[row["document_id"]]
        group_id = input_group_id(task["family"], task["inputs"])
        if task["family"] == "parity":
            inputs = task.get("inputs")
            valid_inputs = (
                isinstance(inputs, dict)
                and set(inputs) == {"integer"}
                and type(inputs["integer"]) is int
                and 0 <= inputs["integer"] <= 255
            )
        else:
            valid_inputs = False
        if not valid_inputs:
            raise ValueError(f"task input is outside the v4 domain: {row['document_id']}")
        if row["duplicate_group_id"] != group_id:
            raise ValueError(f"task input group digest mismatch: {row['document_id']}")
        if task.get("split") != row["split"]:
            raise ValueError(f"task index split differs from document registry: {row['document_id']}")
        if task.get("tag") != expected_tags[group_id]:
            raise ValueError(f"task tag differs from the deterministic category-balanced permutation: {row['document_id']}")
        if tag_category(task["tag"]) != expected_tag_categories[group_id]:
            raise ValueError(f"task tag category mismatch: {row['document_id']}")
        if expected_assignments[group_id] != (row["split"], task["template_index"]):
            raise ValueError(f"stratified input split or template mismatch: {row['document_id']}")
        digit_length = len(str(task["inputs"]["integer"]))
        if task.get("operand_decimal_digits") != digit_length:
            raise ValueError(f"operand length metadata mismatch: {row['document_id']}")
        length_counts[(row["split"], task["template_index"], task["target"], digit_length)] += 1
        if task["template_index"] not in TEMPLATE_SPLITS[row["split"]]:
            raise ValueError(f"template is assigned to more than one split: {row['document_id']}")
        if task["family"] not in TEMPLATES or not 0 <= task["template_index"] < len(TEMPLATES[task["family"]]):
            raise ValueError(f"unknown family or prompt template: {row['document_id']}")
        if row["source_id"] != source["source_id"] or row["source_revision"] != source["source_revision"]:
            raise ValueError(f"source provenance mismatch: {row['document_id']}")
        key = normalized(text)
        if key in normalized_seen and normalized_seen[key][0] != row["split"]:
            exact_duplicates.append(
                {"left": normalized_seen[key][1], "right": row["document_id"]}
            )
        else:
            normalized_seen[key] = (row["split"], row["document_id"])
        payloads[row["document_id"]] = data

    if source["source_sha256"] != sha(
        b"".join(
            payloads[row["payload_path"].split("/")[-1].removesuffix(".txt")]
            for row in sorted(documents, key=lambda item: item["payload_path"])
        )
    ):
        raise ValueError("source aggregate digest mismatch")
    if (
        source["source_id"] != "task006-objective-a-v4"
        or source["source_reference"] != "project-authored-objective-a-v4"
        or source["training_permission"] != "approved"
        or source["review_status"] != "approved"
    ):
        raise ValueError("v4 source provenance or project-authored permission is not approved")

    for left, right in itertools.combinations(documents, 2):
        left_text = payloads[left["document_id"]].decode("utf-8")
        right_text = payloads[right["document_id"]].decode("utf-8")
        score = jaccard(left_text, right_text)
        all_pairs.append((score, left, right))
        if score >= THRESHOLD and left["split"] != right["split"]:
            left_task = families[left["document_id"]]
            right_task = families[right["document_id"]]
            pair_class = template_relation(left_task, right_task)
            near_duplicate_classes[pair_class] += 1
            cross_near_duplicates.append(
                {
                    "left_document_id": left["document_id"],
                    "left_split": left["split"],
                    "left_family": left_task["family"],
                    "left_template_index": left_task["template_index"],
                    "right_document_id": right["document_id"],
                    "right_split": right["split"],
                    "right_family": right_task["family"],
                    "right_template_index": right_task["template_index"],
                    "template_relation": pair_class,
                    "character_trigram_jaccard": round(score, 6),
                }
            )

    fit_bytes = (DATASET / "tokenizer-fit.jsonl").read_bytes()
    fit_lines = fit_bytes.splitlines(keepends=True)
    fit = json.loads(fit_bytes)
    train_rows = [row for row in documents if row["split"] == "train"]
    train_manifest = b"".join(canonical(row) for row in train_rows)
    train_hash = sha(train_manifest)
    training_payloads = [payloads[row["document_id"]] for row in train_rows]
    merges = train_merges(training_payloads, fit["requested_merges"])
    computed_artifact = serialize_artifact(merges)
    artifact_bytes = (DATASET / "tokenizer.tsv").read_bytes()
    if fit["training_split"] != "train" or fit["train_records"] != len(train_rows):
        raise ValueError("tokenizer fit is not bound to the complete train split")
    if fit["training_manifest_sha256"] != train_hash:
        raise ValueError("tokenizer fit record has the wrong train manifest digest")
    if computed_artifact != artifact_bytes or sha(artifact_bytes) != fit["artifact_sha256"]:
        raise ValueError("independent train-only tokenizer fit does not match the artifact")
    if sha(artifact_bytes) != index["tokenizer_artifact_sha256"] or sha(fit_bytes) != index["tokenizer_fit_record_sha256"]:
        raise ValueError("tokenizer identity is not bound into task index")

    token_counts = {}
    answer_prefix_counts = {}
    answer_start_counts = {}
    generation_prompt_prefix_counts = {}
    answer_start_boundary_rows = []
    answer_start_unaligned_rows = []
    answer_end_boundary_positions = {}
    answer_bearing_target_positions = {}
    class_completion_token_ids = {}
    expansions = token_expansions(merges)
    for row in documents:
        task = families[row["document_id"]]
        data = payloads[row["document_id"]]
        tokens = encode(data, merges)
        target_bytes = task["target"].encode("ascii")
        target_start = task["answer_start_byte_offset"]
        target_end = task["target_end_byte_offset"]
        if (
            target_start < 0
            or target_end - target_start != len(target_bytes)
            or data[target_start:target_end] != target_bytes
            or data.count(target_bytes) != 1
        ):
            raise ValueError(f"answer must occur exactly once at the indexed offset: {row['document_id']}")
        family = task["family"]
        values = task["inputs"]
        template_index = task["template_index"]
        if family == "parity":
            expected_target = "even" if values["integer"] % 2 == 0 else "odd"
            expected_text = TEMPLATES[family][template_index].format(
                n=values["integer"], tag=task["tag"], label=expected_target
            )
        else:
            raise ValueError(f"unknown task family: {family}")
        if task["target"] != expected_target:
            raise ValueError(f"answer does not match independently recomputed task: {row['document_id']}")
        if data != expected_text.encode("utf-8"):
            raise ValueError(f"prompt or rule wording differs from the independent v4 template: {row['document_id']}")
        if data[:target_start] != expected_text[: -len(expected_target)].encode("utf-8"):
            raise ValueError(f"indexed prompt boundary disagrees with its rule text: {row['document_id']}")
        tag_start = expected_text.rfind(task["tag"], 0, target_start)
        prompt_end = task["prompt_completion_start_byte_offset"]
        if prompt_end != tag_start + len(task["tag"]) or prompt_end > target_start:
            raise ValueError(f"generation prompt boundary is not immediately after its tag: {row['document_id']}")
        completion = data[prompt_end:target_end]
        if completion != b"=" + target_bytes:
            raise ValueError(f"class completion must begin with the shared delimiter: {row['document_id']}")
        completion_tokens = encode(completion, merges)
        if len(completion_tokens) != 1:
            raise ValueError(f"class completion must be exactly one BPE token: {row['document_id']}")
        existing_token = class_completion_token_ids.setdefault(task["target"], completion_tokens[0])
        if existing_token != completion_tokens[0]:
            raise ValueError(f"class completion token identity is inconsistent: {row['document_id']}")
        if str(values["integer"]).encode("ascii") not in data[:prompt_end]:
            raise ValueError(f"generation prompt truncates its parity operand: {row['document_id']}")
        answer_start_boundary = byte_boundary_token_index(tokens, target_start, expansions)
        answer_end_boundary = byte_boundary_token_index(tokens, target_end, expansions)
        prompt_boundary = byte_boundary_token_index(tokens, prompt_end, expansions)
        if prompt_boundary is None:
            raise ValueError(f"generation prompt splits a BPE token: {row['document_id']}")
        prompt_tokens = encode(data[:prompt_end], merges)
        if tokens[:prompt_boundary] != prompt_tokens:
            raise ValueError(f"generation prompt encoding differs from the full-sequence prefix: {row['document_id']}")
        if answer_end_boundary is None:
            raise ValueError(f"answer end falls inside a BPE token: {row['document_id']}")
        if answer_end_boundary != len(encode(data[:target_end], merges)):
            raise ValueError(f"answer end position differs from independently encoded prefix: {row['document_id']}")
        answer_end_boundary_positions[row["document_id"]] = answer_end_boundary
        if answer_start_boundary is None:
            answer_start_unaligned_rows.append(row["document_id"])
        else:
            answer_start_boundary_rows.append(row["document_id"])
        answer_start_counts[row["document_id"]] = len(encode(data[:target_start], merges))
        generation_prompt_prefix_counts[row["document_id"]] = len(prompt_tokens)
        prefix = data[: task["target_end_byte_offset"]]
        answer_prefix_counts[row["document_id"]] = len(encode(prefix, merges))
        token_counts[row["document_id"]] = len(tokens)
        if len(tokens) != task["payload_bpe_tokens"]:
            raise ValueError(f"task index token count mismatch: {row['document_id']}")
        if answer_prefix_counts[row["document_id"]] != task["answer_prefix_bpe_tokens"]:
            raise ValueError(f"task index answer position mismatch: {row['document_id']}")
        if generation_prompt_prefix_counts[row["document_id"]] != task["generation_prompt_prefix_bpe_tokens"]:
            raise ValueError(f"task index generation-prompt position mismatch: {row['document_id']}")
        bearing_positions = []
        byte_offset = 0
        for target_position, token in enumerate(tokens):
            token_end = byte_offset + len(expansions[token])
            if byte_offset < target_end and token_end > target_start:
                bearing_positions.append(target_position)
            byte_offset = token_end
        if byte_offset != len(data) or not bearing_positions:
            raise ValueError(f"answer-bearing token span is incomplete: {row['document_id']}")
        answer_bearing_target_positions[row["document_id"]] = bearing_positions
    if any(not 1 <= value <= 31 for value in token_counts.values()):
        raise ValueError("a document does not fit exactly one padded 32-target window")
    if any(value > 32 for value in answer_prefix_counts.values()):
        raise ValueError("an answer falls outside the first 32 supervised targets")
    if any(value > 32 for value in answer_end_boundary_positions.values()):
        raise ValueError("an answer end falls outside the first 32 supervised targets")

    split_counts = Counter(row["split"] for row in documents)
    family_counts = Counter((row["split"], families[row["document_id"]]["family"]) for row in documents)
    expected_split_counts = {"train": 40, "validation": 12, "test": 12}
    expected_family_counts = {
        (split, family): expected_split_counts[split]
        for split in SPLITS
        for family in FAMILIES
    }
    if dict(split_counts) != expected_split_counts or dict(family_counts) != expected_family_counts:
        raise ValueError("unexpected split or task-family balance")

    target_counts = Counter(
        (row["split"], families[row["document_id"]]["family"], families[row["document_id"]]["target"])
        for row in documents
    )
    minimum_target_classes = {"parity": 2}
    for split in SPLITS:
        for family in FAMILIES:
            observed = {
                target
                for row_split, row_family, target in target_counts
                if row_split == split and row_family == family
            }
            if len(observed) < minimum_target_classes[family]:
                raise ValueError(f"insufficient answer-class coverage in {split}/{family}")

    template_target_counts = Counter(
        (
            row["split"],
            families[row["document_id"]]["family"],
            families[row["document_id"]]["template_index"],
            families[row["document_id"]]["target"],
        )
        for row in documents
    )
    for split in SPLITS:
        for family in FAMILIES:
            for template_index in TEMPLATE_SPLITS[split]:
                classes = {
                    target
                    for row_split, row_family, row_template, target in template_target_counts
                    if (row_split, row_family, row_template)
                    == (split, family, template_index)
                }
                if len(classes) < 2:
                    raise ValueError(f"one prompt template collapses to a single answer in {split}/{family}/{template_index}")
                if classes != {"even", "odd"}:
                    raise ValueError(f"parity template does not contain both classes in {split}/{template_index}")
                even_count = template_target_counts[(split, family, template_index, "even")]
                odd_count = template_target_counts[(split, family, template_index, "odd")]
                if even_count != odd_count:
                    raise ValueError(
                        f"answer classes are not balanced in {split}/{template_index}"
                    )

    for split in SPLITS:
        for template_index in sorted(TEMPLATE_SPLITS[split]):
            for target in ("even", "odd"):
                observed = {
                    digit_length: length_counts[(split, template_index, target, digit_length)]
                    for digit_length in (1, 2, 3)
                }
                expected_lengths = {
                    digit_length: class_length_quota(
                        split, template_index, target, digit_length
                    )
                    for digit_length in (1, 2, 3)
                }
                if observed != expected_lengths:
                    raise ValueError(
                        f"decimal operand lengths are not balanced as specified in {split}/{template_index}/{target}"
                    )
    validation_length_classes = Counter(
        (task["operand_decimal_digits"], task["target"])
        for task in examples
        if task["split"] == "validation"
    )
    validation_length_only_accuracy = sum(
        max(
            validation_length_classes[(digit_length, "even")],
            validation_length_classes[(digit_length, "odd")],
        )
        for digit_length in (1, 2, 3)
    )
    if validation_length_only_accuracy != 6:
        raise ValueError("validation admits a decimal-length-only classifier above balanced chance")
    validation_first_digit_parity = Counter(
        (int(str(task["inputs"]["integer"])[0]) % 2, task["target"])
        for task in examples
        if task["split"] == "validation"
    )
    validation_first_digit_parity_accuracy = sum(
        max(
            validation_first_digit_parity[(leading_parity, "even")],
            validation_first_digit_parity[(leading_parity, "odd")],
        )
        for leading_parity in (0, 1)
    )
    if validation_first_digit_parity_accuracy > 8:
        raise ValueError("validation admits a first-decimal-digit-parity shortcut above 8/12")
    validation_second_digit = Counter(
        (
            int(str(task["inputs"]["integer"])[min(1, len(str(task["inputs"]["integer"])) - 1)]) % 2)
            == (task["target"] == "odd")
            for task in examples
            if task["split"] == "validation"
        )
    validation_inverted_three_digit = Counter(
        (
            (int(str(task["inputs"]["integer"])[min(1, len(str(task["inputs"]["integer"])) - 1)]) % 2)
            ^ (len(str(task["inputs"]["integer"])) == 3)
        )
        == (task["target"] == "odd")
        for task in examples
        if task["split"] == "validation"
    )
    validation_digital_root = Counter(
        digit_root_parity(task["inputs"]["integer"]) == (task["target"] == "odd")
        for task in examples
        if task["split"] == "validation"
    )
    validation_shortcut_accuracies = {
        "second_decimal_digit_with_short_input_fallback": validation_second_digit[True],
        "second_decimal_digit_inverted_for_three_digits": validation_inverted_three_digit[True],
        "digital_root_parity": validation_digital_root[True],
    }
    if any(accuracy >= 10 for accuracy in validation_shortcut_accuracies.values()):
        raise ValueError("validation admits a positional or digital-root shortcut at the learning gate")
    three_digit_middle_match = sum(
        ((int(str(task["inputs"]["integer"])[1]) % 2) == (task["target"] == "odd"))
        for task in examples
        if task["split"] == "validation" and task["operand_decimal_digits"] == 3
    )
    if three_digit_middle_match != 3:
        raise ValueError("three-digit validation must balance middle-digit parity")
    validation_three_digit_rows = [
        task
        for task in examples
        if task["split"] == "validation" and task["operand_decimal_digits"] == 3
    ]
    validation_prefix_classes = Counter(
        (int(str(task["inputs"]["integer"])[:2]), task["target"])
        for task in validation_three_digit_rows
    )
    validation_three_digit_prefix_max_accuracy = sum(
        max(
            validation_prefix_classes[(prefix, "even")],
            validation_prefix_classes[(prefix, "odd")],
        )
        for prefix in {int(str(task["inputs"]["integer"])[:2]) for task in validation_three_digit_rows}
    )
    if validation_three_digit_prefix_max_accuracy != 4:
        raise ValueError("validation must contain two conflicting three-digit tens-prefix pairs")
    expected_validation_numbers = {
        template_index: {
            target: set(VALIDATION_THREE_DIGIT_NUMBERS_BY_TEMPLATE[template_index][target])
            for target in ("even", "odd")
        }
        for template_index in sorted(TEMPLATE_SPLITS["validation"])
    }
    for template_index, classes in expected_validation_numbers.items():
        observed = {
            target: {
                task["inputs"]["integer"]
                for task in validation_three_digit_rows
                if task["template_index"] == template_index and task["target"] == target
            }
            for target in ("even", "odd")
        }
        if observed != classes:
            raise ValueError("validation prefix-collision examples are not assigned to their frozen templates")

    for template_index in VALIDATION_THREE_DIGIT_NUMBERS_BY_TEMPLATE:
        prefixes = {
            task["inputs"]["integer"] // 10
            for task in validation_three_digit_rows
            if task["template_index"] == template_index
        }
        colliding_prefixes = {
            prefix for prefix in prefixes
            if all(
                any(
                    task["template_index"] == template_index
                    and task["inputs"]["integer"] // 10 == prefix
                    and task["target"] == target
                    for task in validation_three_digit_rows
                )
                for target in ("even", "odd")
            )
        }
        if len(colliding_prefixes) != 1:
            raise ValueError("each validation template must contain one opposite-label prefix pair")
        collision_prefix = next(iter(colliding_prefixes))
        collision_categories = {
            tag_category(task["tag"])
            for task in validation_three_digit_rows
            if task["template_index"] == template_index
            and task["inputs"]["integer"] // 10 == collision_prefix
        }
        if len(collision_categories) != 1:
            raise ValueError(
                "same-prefix opposite-label validation rows must share a tag category"
            )

    validation_rows = [task for task in examples if task["split"] == "validation"]
    validation_masked_operand_tag_lookup_accuracy = lookup_max_accuracy(
        validation_rows,
        lambda task: (
            task["inputs"]["integer"] // 10,
            tag_category(task["tag"]),
        ),
    )
    validation_masked_operand_template_tag_lookup_accuracy = lookup_max_accuracy(
        validation_rows,
        lambda task: (
            task["template_index"],
            task["inputs"]["integer"] // 10,
            tag_category(task["tag"]),
        ),
    )
    validation_middle_parity_template_tag_lookup_accuracy = lookup_max_accuracy(
        validation_rows,
        lambda task: (
            task["template_index"],
            (task["inputs"]["integer"] // 10) % 10 % 2
            if task["operand_decimal_digits"] > 1 else None,
            tag_category(task["tag"]),
        ),
    )
    validation_masked_third_digit_preserve_short_lookup_accuracy = lookup_max_accuracy(
        validation_rows,
        lambda task: (
            task["template_index"],
            task["inputs"]["integer"]
            if task["operand_decimal_digits"] < 3
            else task["inputs"]["integer"] // 10,
            tag_category(task["tag"]),
        ),
    )
    validation_middle_parity_input_parity_fallback_lookup_accuracy = lookup_max_accuracy(
        validation_rows,
        lambda task: (
            task["template_index"],
            (task["inputs"]["integer"]
             if task["operand_decimal_digits"] == 1
             else task["inputs"]["integer"] // 10) % 2,
            tag_category(task["tag"]),
        ),
    )
    validation_three_digit_masked_operand_tag_lookup_accuracy = lookup_max_accuracy(
        validation_three_digit_rows,
        lambda task: (
            task["template_index"],
            task["inputs"]["integer"] // 10,
            tag_category(task["tag"]),
        ),
    )
    validation_tagged_lookup_accuracies = {
        "masked_div10_operand_plus_tag_category": validation_masked_operand_tag_lookup_accuracy,
        "template_masked_operand_plus_tag_category": validation_masked_operand_template_tag_lookup_accuracy,
        "template_middle_parity_constant_one_digit_fallback_plus_tag_category": validation_middle_parity_template_tag_lookup_accuracy,
        "template_masked_third_digit_preserve_short_inputs_plus_tag_category": validation_masked_third_digit_preserve_short_lookup_accuracy,
        "template_middle_parity_one_digit_input_parity_fallback_plus_tag_category": validation_middle_parity_input_parity_fallback_lookup_accuracy,
    }
    if (
        validation_masked_operand_tag_lookup_accuracy >= 11
        or validation_masked_operand_template_tag_lookup_accuracy >= 11
        or validation_middle_parity_template_tag_lookup_accuracy >= 11
        or validation_masked_third_digit_preserve_short_lookup_accuracy >= 11
        or validation_middle_parity_input_parity_fallback_lookup_accuracy >= 11
        or validation_three_digit_masked_operand_tag_lookup_accuracy > 4
    ):
        raise ValueError("validation admits a final-digit-ignoring feature lookup at the learning gate")

    category_counts = Counter(
        (
            task["split"],
            task["template_index"],
            task["target"],
            tag_category(task["tag"]),
        )
        for task in examples
    )
    for split in SPLITS:
        for template_index in TEMPLATE_SPLITS[split]:
            quotas = tag_category_quotas(split, template_index)
            for target in ("even", "odd"):
                observed = {
                    category: category_counts[(split, template_index, target, category)]
                    for category in TAG_POOLS
                }
                if observed != quotas:
                    raise ValueError(
                        f"tag categories leak label information in {split}/{template_index}/{target}"
                    )

    for split in SPLITS:
        ordered_rows = [row for row in documents if row["split"] == split]
        template_ids = sorted(TEMPLATE_SPLITS[split])
        prefix_template_counts = Counter({index: 0 for index in template_ids})
        prefix_class_counts = {
            index: Counter({"even": 0, "odd": 0}) for index in template_ids
        }
        for row in ordered_rows:
            task = families[row["document_id"]]
            template_index = task["template_index"]
            prefix_template_counts[template_index] += 1
            prefix_class_counts[template_index][task["target"]] += 1
            if max(prefix_template_counts.values()) - min(prefix_template_counts.values()) > 1:
                raise ValueError(f"template order is not prefix-balanced in {split}")
            if any(
                abs(counts["even"] - counts["odd"]) > 1
                for counts in prefix_class_counts.values()
            ):
                raise ValueError(f"template answer order is not prefix-balanced in {split}")
        if split == "train":
            first_14 = [families[row["document_id"]] for row in ordered_rows[:14]]
            if Counter(task["target"] for task in first_14) != {"even": 7, "odd": 7}:
                raise ValueError("the first 14 training rows must balance answer classes")
            if Counter(task["template_index"] for task in first_14) != {
                0: 4, 1: 4, 2: 3, 3: 3
            }:
                raise ValueError("the first 14 training rows must cover all templates")
            if Counter(task["operand_decimal_digits"] for task in first_14) != {
                1: 2, 2: 4, 3: 8
            }:
                raise ValueError("the first 14 training rows must cover one-, two-, and three-digit operands")
            for target in ("even", "odd"):
                three_digit_prefix = [
                    task for task in first_14
                    if task["target"] == target and task["operand_decimal_digits"] == 3
                ]
                feature_cells = Counter(
                    (
                        int(str(task["inputs"]["integer"])[1]) % 2 == (target == "odd"),
                        digit_root_parity(task["inputs"]["integer"]) == (target == "odd"),
                    )
                    for task in three_digit_prefix
                )
                if feature_cells != Counter({
                    (True, True): 1,
                    (True, False): 1,
                    (False, True): 1,
                    (False, False): 1,
                }):
                    raise ValueError("the first 14 training rows must balance positional and digital-root parity")
            first_24_counts = Counter(
                families[row["document_id"]]["template_index"]
                for row in ordered_rows[:24]
            )
            if dict(first_24_counts) != {index: 6 for index in template_ids}:
                raise ValueError("the first 24 training rows must cover all four templates evenly")
            first_16 = [families[row["document_id"]] for row in ordered_rows[:16]]
            first_16_template_counts = Counter(task["template_index"] for task in first_16)
            if dict(first_16_template_counts) != {index: 4 for index in template_ids}:
                raise ValueError("the first 16 training rows must cover all four templates four times")
            for template_index in template_ids:
                template_prefix = [
                    task for task in first_16 if task["template_index"] == template_index
                ]
                classes = Counter(task["target"] for task in template_prefix)
                if classes != {"even": 2, "odd": 2}:
                    raise ValueError("the first 16 training rows must balance classes per template")
                lengths_by_class = {
                    target: Counter(
                        task["operand_decimal_digits"]
                        for task in template_prefix
                        if task["target"] == target
                    )
                    for target in ("even", "odd")
                }
                if lengths_by_class["even"] != lengths_by_class["odd"]:
                    raise ValueError("the first 16 training rows leak labels through operand length")
                expected_prefix_categories = [
                    "letter", "punctuation"
                ] if template_index == 3 else ["letter", "digit"]
                category_prefixes = {
                    target: [
                        tag_category(task["tag"])
                        for task in sorted(
                            (task for task in template_prefix if task["target"] == target),
                            key=lambda task: task["document_id"],
                        )
                    ]
                    for target in ("even", "odd")
                }
                if any(value != expected_prefix_categories for value in category_prefixes.values()):
                    raise ValueError("the first 16 training rows leak labels through tag categories")

    templates_by_split_family = {
        (split, family): {
            families[row["document_id"]]["template_index"]
            for row in documents
            if row["split"] == split and families[row["document_id"]]["family"] == family
        }
        for split in SPLITS
        for family in FAMILIES
    }
    if any(
        templates_by_split_family[(split, family)] != TEMPLATE_SPLITS[split]
        for split in SPLITS
        for family in FAMILIES
    ):
        raise ValueError("every family/split must use its reserved template set")
    for family in FAMILIES:
        for left, right in itertools.combinations(SPLITS, 2):
            if templates_by_split_family[(left, family)] & templates_by_split_family[(right, family)]:
                raise ValueError(f"{family} templates leak between {left} and {right}")

    combination_overlap = {}
    input_sets = {
        (split, family): {
            input_group_id(family, families[row["document_id"]]["inputs"])
            for row in documents
            if row["split"] == split and families[row["document_id"]]["family"] == family
        }
        for split in SPLITS
        for family in FAMILIES
    }
    for family in FAMILIES:
        for left, right in itertools.combinations(SPLITS, 2):
            combination_overlap[f"{left}_vs_{right}/{family}"] = sorted(
                input_sets[(left, family)] & input_sets[(right, family)]
            )

    if exact_duplicates:
        raise ValueError("normalized exact duplicate crosses a split boundary")
    if any(combination_overlap.values()):
        raise ValueError("a held-out task input combination appears in another split")
    if cross_near_duplicates:
        raise ValueError("cross-split near-duplicate prompts exceed the fixed threshold")

    max_cross = max(score for score, left, right in all_pairs if left["split"] != right["split"])
    report = {
        "schema_version": 1,
        "dataset_id": identity,
        "manifest_sha256": sha(manifest_bytes),
        "source_registry_sha256": sha(source_bytes),
        "document_registry_sha256": sha(document_bytes),
        "task_index_sha256": sha(index_bytes),
        "tokenizer_artifact_sha256": sha(artifact_bytes),
        "tokenizer_fit_record_sha256": sha(fit_bytes),
        "record_count": len(documents),
        "rows_by_split": {split: split_counts[split] for split in SPLITS},
        "task_examples_by_split_and_family": {
            split: {family: family_counts[(split, family)] for family in FAMILIES}
            for split in SPLITS
        },
        "answer_classes_by_split_and_family": {
            split: {
                family: {
                    target: target_counts[(split, family, target)]
                    for target in sorted(
                        target
                        for row_split, row_family, target in target_counts
                        if row_split == split and row_family == family
                    )
                }
                for family in FAMILIES
            }
            for split in SPLITS
        },
        "answer_classes_by_template": {
            split: {
                family: {
                    str(template_index): {
                        target: template_target_counts[(split, family, template_index, target)]
                        for target in sorted(
                            target
                            for row_split, row_family, row_template, target in template_target_counts
                            if (row_split, row_family, row_template)
                            == (split, family, template_index)
                        )
                    }
                    for template_index in sorted(TEMPLATE_SPLITS[split])
                }
                for family in FAMILIES
            }
            for split in SPLITS
        },
        "decimal_operand_lengths_by_template_and_class": {
            split: {
                str(template_index): {
                    target: {
                        str(digit_length): length_counts[
                            (split, template_index, target, digit_length)
                        ]
                        for digit_length in (1, 2, 3)
                    }
                    for target in ("even", "odd")
                }
                for template_index in sorted(TEMPLATE_SPLITS[split])
            }
            for split in SPLITS
        },
        "validation_length_only_classifier_max_accuracy": validation_length_only_accuracy,
        "validation_first_decimal_digit_parity_classifier_max_accuracy": validation_first_digit_parity_accuracy,
        "validation_simple_shortcut_classifier_max_accuracies": validation_shortcut_accuracies,
        "validation_three_digit_middle_digit_parity_accuracy": three_digit_middle_match,
        "validation_three_digit_tens_prefix_only_max_accuracy": validation_three_digit_prefix_max_accuracy,
        "validation_tagged_shortcut_lookup_max_accuracies": validation_tagged_lookup_accuracies,
        "validation_three_digit_masked_operand_tag_lookup_max_accuracy": validation_three_digit_masked_operand_tag_lookup_accuracy,
        "validation_first_decimal_digit_parity_counts": {
            str(parity): {
                target: validation_first_digit_parity[(parity, target)]
                for target in ("even", "odd")
            }
            for parity in (0, 1)
        },
        "tag_categories_by_template_and_class": {
            split: {
                str(template_index): {
                    target: {
                        category: category_counts[(split, template_index, target, category)]
                        for category in TAG_POOLS
                    }
                    for target in ("even", "odd")
                }
                for template_index in sorted(TEMPLATE_SPLITS[split])
            }
            for split in SPLITS
        },
        "supervised_targets_by_split": {
            split: sum(
                token_counts[row["document_id"]] + 1
                for row in documents
                if row["split"] == split
            )
            for split in SPLITS
        },
        "templates_by_split_and_family": {
            split: {
                family: sorted(templates_by_split_family[(split, family)])
                for family in FAMILIES
            }
            for split in SPLITS
        },
        "template_prefix_balanced_order": True,
        "first_24_train_template_counts": {str(index): 6 for index in sorted(TEMPLATE_SPLITS["train"])},
        "first_16_train_template_counts": {str(index): 4 for index in sorted(TEMPLATE_SPLITS["train"])},
        "first_16_train_labels_balanced_by_template": True,
        "first_16_train_operand_lengths_balanced_by_template_and_label": True,
        "first_14_train_classes_balanced": True,
        "first_16_train_tag_categories_balanced_by_template_and_label": True,
        "exact_task_prompt_rules_verified": True,
        "semantic_input_groups_unique_across_splits": True,
        "unique_neutral_casefold_tags": True,
        "tag_categories_balanced_by_template_and_answer": True,
        "completion_delimiter_uniform_across_splits": "=",
        "class_completion_token_ids": {
            f"={label}": class_completion_token_ids[label]
            for label in sorted(class_completion_token_ids)
        },
        "class_completion_is_one_bpe_token_for_every_row": True,
        "generation_prompt_is_token_boundary_safe": True,
        "controlled_rule": "even if integer modulo 2 is 0; otherwise odd",
        "template_overlap_between_splits": {
            f"{left}_vs_{right}/{family}": sorted(
                templates_by_split_family[(left, family)]
                & templates_by_split_family[(right, family)]
            )
            for family in FAMILIES
            for left, right in itertools.combinations(SPLITS, 2)
        },
        "normalized_exact_cross_split_duplicates": exact_duplicates,
        "near_duplicate_threshold": THRESHOLD,
        "cross_split_near_duplicate_pairs": cross_near_duplicates,
        "cross_split_near_duplicate_pair_count": len(cross_near_duplicates),
        "cross_split_near_duplicate_pair_classes": {
            pair_class: near_duplicate_classes[pair_class]
            for pair_class in (
                "same_family_same_template",
                "same_family_different_template",
                "cross_family",
            )
        },
        "max_cross_split_character_trigram_jaccard": round(max_cross, 6),
        "heldout_input_combination_overlap": combination_overlap,
        "tokenizer_fit": {
            "fit_split": fit["training_split"],
            "fit_records": fit["train_records"],
            "train_manifest_sha256_recomputed": train_hash,
            "artifact_recomputed_by_separate_standard_library_audit": True,
            "heldout_rows_used_in_fit": 0,
        },
        "bpe_payload_token_count_min": min(token_counts.values()),
        "bpe_payload_token_count_max": max(token_counts.values()),
        "answer_bpe_position_max": max(answer_prefix_counts.values()),
        "answer_prompt_bpe_position_max": max(answer_start_counts.values()),
        "answer_start_bpe_boundary_aligned_count": len(answer_start_boundary_rows),
        "answer_start_bpe_boundary_unaligned_document_ids": answer_start_unaligned_rows,
        "generation_prompt_boundary_aligned_count": len(generation_prompt_prefix_counts),
        "generation_prompt_bpe_position_min": min(generation_prompt_prefix_counts.values()),
        "generation_prompt_bpe_position_max": max(generation_prompt_prefix_counts.values()),
        "answer_end_bpe_boundary_aligned_count": len(answer_end_boundary_positions),
        "answer_end_bpe_position_max": max(answer_end_boundary_positions.values()),
        "answer_bearing_target_positions": answer_bearing_target_positions,
        "answer_bearing_supervised_targets_by_split": {
            split: sum(
                len(answer_bearing_target_positions[row["document_id"]])
                for row in documents
                if row["split"] == split
            )
            for split in SPLITS
        },
        "answer_only_boundary_ready": not answer_start_unaligned_rows,
        "answers_appear_once_after_their_inputs": True,
        "all_answers_within_first_32_target_positions": True,
        "assessment": "authored-synthetic-parity-control-only",
        "human_quality_review": "not-performed",
        "public_test_used_for_model_selection": False,
        "limitations": [
            "One synthetic parity task tests label prediction across split-exclusive prompt templates with a shared completion delimiter, not broad reasoning or cybersecurity competence.",
            "The corpus contains 40 training and 12 examples in each held-out split; estimates are descriptive and are not powered generalization claims.",
            "The test split is in the public repository and is not secret; runtime access logging does not prevent a human from reading it.",
            f"No cross-split pair exceeds the fixed {THRESHOLD:.2f} character-trigram similarity threshold; semantic similarity can still escape this surface metric.",
            "Character-trigram similarity misses semantic leakage; the task index is needed to detect input-combination overlap.",
            "The tokenizer is fit only on the train split, but shared task vocabulary across splits is intentional and does not imply independent lexical domains.",
            f"{len(answer_start_unaligned_rows)} answer starts fall inside a BPE token; answer-bearing loss includes the intersecting token and is not strict answer-only loss for those rows.",
            "This is AI-authored project synthetic data with an independent automated audit; a human quality review remains required before experiment admission.",
        ],
    }
    return json.dumps(report, ensure_ascii=True, sort_keys=True, indent=2) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rendered = build()
    if args.write:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(rendered, encoding="utf-8")
    elif not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != rendered:
        raise SystemExit("Objective A v4 audit differs; regenerate without --check")
    print(f"{OUTPUT.relative_to(ROOT)}: SHA-256 {sha(rendered.encode('utf-8'))}")


if __name__ == "__main__":
    main()
