"""Generate a semantically split parity-rule Objective A v4 corpus."""

import argparse
import hashlib
import importlib.util
import json
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets/task006-objective-a-v4"
SPLIT_SEED = "task006-objective-a-v4-length-balanced-sha256-group-252900"
SELECTION_SEED = "task006-objective-a-v4-position-proxy-balanced-select-2600"
FAMILIES = ("parity",)
SPLITS = ("train", "validation", "test")
COUNTS = {"train": 40, "validation": 12, "test": 12}
TEMPLATE_SPLITS = {
    "train": (0, 1, 2, 3),
    "validation": (4, 5),
    "test": (6, 7),
}
TAG_POOLS = {
    "letter": tuple(string.ascii_lowercase),
    "digit": tuple(string.digits),
    "punctuation": tuple(char for char in string.punctuation if char not in "=:->"),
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


def load_tokenizer_oracle():
    path = ROOT / "tools/tokenizer_data_oracle.py"
    spec = importlib.util.spec_from_file_location("task006_tokenizer_oracle", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the independent tokenizer reference")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOKENIZER_ORACLE = load_tokenizer_oracle()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def canonical(row):
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def input_group_id(family, inputs):
    group = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("ascii")
    return sha(b"XYNOOS-TASK-INPUT-GROUP-V1\0" + family.encode("ascii") + b"\0" + group)


def candidate_rank(group_id):
    return hashlib.sha256(
        b"XYNOOS-TASK-STRATIFIED-SELECT-V2\0"
        + SELECTION_SEED.encode("ascii")
        + b"\0"
        + bytes.fromhex(group_id)
    ).digest()


def candidate_split(group_id):
    digest = hashlib.sha256(f"1\0{SPLIT_SEED}\0{group_id}".encode("ascii")).digest()
    prefix = int.from_bytes(digest[:8], "big")
    if prefix * 100 < 80 * 2**64:
        return "train"
    if prefix * 100 < 90 * 2**64:
        return "validation"
    return "test"


def candidate_inputs(family):
    if family == "parity":
        for number in range(256):
            yield {"integer": number}


def digit_root_parity(number):
    root = 0 if number == 0 else (number - 1) % 9 + 1
    return root % 2


def validation_quota(template_index, target, digit_length):
    return VALIDATION_CLASS_LENGTH_QUOTAS[template_index][target][digit_length]


def class_length_quota(split, template_index, target, digit_length):
    if split == "validation":
        return validation_quota(template_index, target, digit_length)
    return TEMPLATE_LENGTH_QUOTAS[split][template_index][digit_length]


def selected_validation_candidates(ranked, digit_length, target, count):
    if digit_length == 1:
        chosen = ranked[:count]
    elif digit_length == 3:
        by_number = {candidate[2]["integer"]: candidate for candidate in ranked}
        chosen = []
        for template_index in TEMPLATE_SPLITS["validation"]:
            for number in VALIDATION_THREE_DIGIT_NUMBERS_BY_TEMPLATE[template_index][target]:
                candidate = by_number.get(number)
                if candidate is None:
                    raise ValueError(
                        f"required prefix-collision validation input {number} is outside its split"
                    )
                chosen.append(candidate)
    else:
        target_parity = int(target == "odd")
        cells = {}
        for candidate in ranked:
            number = candidate[2]["integer"]
            feature = (
                int(str(number)[0]) % 2,
                digit_root_parity(number) == target_parity,
            )
            cells.setdefault(feature, []).append(candidate)
        required = VALIDATION_TWO_DIGIT_FEATURES[target]
        chosen = []
        for feature in required:
            if not cells.get(feature):
                raise ValueError(
                    f"validation lacks a balanced {digit_length}-digit shortcut-control stratum"
                )
            chosen.append(cells[feature][0])
        if len(chosen) != count:
            raise ValueError("validation feature strata do not match the class quota")
    if len(chosen) != count:
        raise ValueError(f"validation lacks its {digit_length}-digit class quota")
    return chosen


def selected_train_candidates(ranked, digit_length, target, count):
    if digit_length == 2:
        target_parity = int(target == "odd")
        matching = [
            candidate for candidate in ranked
            if digit_root_parity(candidate[2]["integer"]) == target_parity
        ]
        mismatching = [candidate for candidate in ranked if candidate not in matching]
        if count < 3 or not matching or not mismatching:
            raise ValueError("training prefix lacks a balanced two-digit digital-root control")
        ordered = [matching[0], None, mismatching[0]]
        selected_ids = {matching[0][1], mismatching[0][1]}
        remainder = [candidate for candidate in ranked if candidate[1] not in selected_ids]
        for index in range(count):
            if index >= len(ordered):
                ordered.append(None)
            if ordered[index] is None:
                ordered[index] = remainder.pop(0)
        if len(ordered) < count:
            raise ValueError("training split lacks its required two-digit rows")
        return ordered[:count]
    if digit_length != 3:
        if len(ranked) < count:
            raise ValueError("training split lacks its required digit-length rows")
        return ranked[:count]

    target_parity = int(target == "odd")
    feature_cells = {}
    for candidate in ranked:
        number = candidate[2]["integer"]
        feature = ((number // 10) % 10 % 2 == target_parity, digit_root_parity(number) == target_parity)
        feature_cells.setdefault(feature, []).append(candidate)
    slots = [None] * count
    selected_ids = set()
    for index, feature in TRAIN_PREFIX_THREE_DIGIT_SLOTS[target].items():
        candidates = feature_cells.get(feature, [])
        if not candidates:
            raise ValueError("training prefix lacks a balanced three-digit positional control")
        slots[index] = candidates[0]
        selected_ids.add(candidates[0][1])
    remaining = iter(candidate for candidate in ranked if candidate[1] not in selected_ids)
    for index, candidate in enumerate(slots):
        if candidate is None:
            try:
                slots[index] = next(remaining)
            except StopIteration as error:
                raise ValueError("training split lacks its required three-digit rows") from error
    return slots


def render_candidate(family, inputs, template_index, tag):
    if family != "parity":
        raise ValueError(f"unsupported Objective A v4 family: {family}")
    number = inputs["integer"]
    label = "odd" if number % 2 else "even"
    text = TEMPLATES[family][template_index].format(n=number, tag=tag, label=label)
    return text, label


def select_examples():
    selected = []
    for family in FAMILIES:
        strata = {}
        for inputs in candidate_inputs(family):
            group_id = input_group_id(family, inputs)
            _, target = render_candidate(family, inputs, 0, "")
            digit_length = len(str(inputs["integer"]))
            split = candidate_split(group_id)
            strata.setdefault((digit_length, target, split), []).append(
                (candidate_rank(group_id), group_id, inputs)
            )
        rows_by_template_length = {
            (split, template_index, target, digit_length): []
            for split in SPLITS
            for template_index in TEMPLATE_SPLITS[split]
            for target in ("even", "odd")
            for digit_length in (1, 2, 3)
        }
        for digit_length in (1, 2, 3):
            for target in ("even", "odd"):
                for split in SPLITS:
                    ranked = sorted(strata.get((digit_length, target, split), []))
                    total_quota = sum(
                        class_length_quota(split, template_index, target, digit_length)
                        for template_index in TEMPLATE_SPLITS[split]
                    )
                    if split == "train":
                        ranked = selected_train_candidates(
                            ranked, digit_length, target, total_quota
                        )
                    elif split == "validation":
                        ranked = selected_validation_candidates(
                            ranked, digit_length, target, total_quota
                        )
                    else:
                        ranked = ranked[:total_quota]
                    if len(ranked) != total_quota:
                        raise ValueError(
                            f"insufficient {family}/{target}/{digit_length}-digit {split} inputs"
                        )
                    cursor = 0
                    for template_index in TEMPLATE_SPLITS[split]:
                        quota = class_length_quota(
                            split, template_index, target, digit_length
                        )
                        chosen = ranked[cursor : cursor + quota]
                        if len(chosen) != quota:
                            raise ValueError(
                                f"insufficient {family}/{target}/{digit_length}-digit inputs"
                            )
                        for _, group_id, inputs in chosen:
                            rows_by_template_length[
                                (split, template_index, target, digit_length)
                            ].append({
                                "split": split,
                                "family": family,
                                "inputs": inputs,
                                "target": target,
                                "template_index": template_index,
                                "integer_decimal_digits": digit_length,
                                "duplicate_group_id": group_id,
                            })
                        cursor += quota

        for split in SPLITS:
            template_rows = []
            for template_index in TEMPLATE_SPLITS[split]:
                by_target = {"even": [], "odd": []}
                for target in ("even", "odd"):
                    if split == "train":
                        lengths = TRAIN_LENGTH_ORDER[template_index][target]
                    else:
                        lengths = tuple(
                            digit_length
                            for digit_length in (1, 2, 3)
                            for _ in range(
                                class_length_quota(
                                    split, template_index, target, digit_length
                                )
                            )
                        )
                    for digit_length in lengths:
                        bucket = rows_by_template_length[
                            (split, template_index, target, digit_length)
                        ]
                        if not bucket:
                            raise ValueError("template length order exceeds its assigned rows")
                        by_target[target].append(bucket.pop(0))
                    if any(
                        rows_by_template_length[(split, template_index, target, digit_length)]
                        for digit_length in (1, 2, 3)
                    ):
                        raise ValueError("template length order did not consume assigned rows")
                if len(by_target["even"]) != len(by_target["odd"]):
                    raise ValueError(f"unbalanced answer classes in {split}/{template_index}")
                local_rows = []
                for offset in range(len(by_target["even"])):
                    target_order = (
                        ("odd", "even")
                        if split == "train" and template_index == 3
                        else ("even", "odd")
                    )
                    for target in target_order:
                        local_rows.append(by_target[target][offset])
                template_rows.append(local_rows)
            rows = [
                rows_for_template[offset]
                for offset in range(max(map(len, template_rows)))
                for rows_for_template in template_rows
                if offset < len(rows_for_template)
            ]
            for selection_order, row in enumerate(rows):
                row["selection_order"] = selection_order
            if len(rows) != COUNTS[split] or {row["target"] for row in rows} != {"even", "odd"}:
                raise ValueError(f"unexpected row or class count in {split}/{family}")
            selected.extend(rows)

    category_assignments = {}
    for split, template_index, target in sorted(
        {(row["split"], row["template_index"], row["target"]) for row in selected}
    ):
        if split == "train" and template_index == 3:
            quotas = {"letter": 3, "digit": 0, "punctuation": 2}
        elif split == "train":
            quotas = {"letter": 2, "digit": 1, "punctuation": 2}
        elif template_index in {4, 6}:
            quotas = {"letter": 1, "digit": 1, "punctuation": 1}
        else:
            quotas = {"letter": 1, "digit": 0, "punctuation": 2}
        group_rows = [
            row for row in selected
            if (row["split"], row["template_index"], row["target"])
            == (split, template_index, target)
        ]
        if split == "train":
            prefix_categories = ["letter", "punctuation"] if template_index == 3 else ["letter", "digit"]
            fixed_prefix = sorted(group_rows, key=lambda row: row["selection_order"])[:2]
            if len(fixed_prefix) != len(prefix_categories):
                raise ValueError("training tag prefix does not cover two examples")
            for row, category in zip(fixed_prefix, prefix_categories):
                category_assignments[row["duplicate_group_id"]] = category
                quotas[category] -= 1
            group_rows = [row for row in group_rows if row not in fixed_prefix]
        elif split == "validation":
            collision_numbers = VALIDATION_COLLISION_NUMBERS_BY_TEMPLATE[template_index]
            fixed_collisions = [
                row for row in group_rows
                if row["inputs"]["integer"] in collision_numbers
            ]
            category = VALIDATION_COLLISION_TAG_CATEGORIES[template_index]
            for row in fixed_collisions:
                category_assignments[row["duplicate_group_id"]] = category
                quotas[category] -= 1
            group_rows = [row for row in group_rows if row not in fixed_collisions]
        ranked = sorted(
            group_rows,
            key=lambda row: (
                hashlib.sha256(
                    b"XYNOOS-TASK-TAG-CATEGORY-V1\0"
                    + bytes.fromhex(row["duplicate_group_id"])
                ).digest(),
                row["duplicate_group_id"],
            ),
        )
        if sum(quotas.values()) != len(ranked):
            raise ValueError("tag category quotas do not match the template class size")
        cursor = 0
        for category in ("letter", "digit", "punctuation"):
            for row in ranked[cursor : cursor + quotas[category]]:
                category_assignments[row["duplicate_group_id"]] = category
            cursor += quotas[category]

    tag_by_group = {}
    for category, available_tags in TAG_POOLS.items():
        category_rows = [
            row for row in selected if category_assignments[row["duplicate_group_id"]] == category
        ]
        ranked_rows = sorted(
            category_rows,
            key=lambda row: (
                hashlib.sha256(
                    b"XYNOOS-TASK-TAG-PERMUTATION-V1\0"
                    + bytes.fromhex(row["duplicate_group_id"])
                ).digest(),
                row["duplicate_group_id"],
            ),
        )
        ranked_tags = sorted(
            available_tags,
            key=lambda tag: (
                hashlib.sha256(b"XYNOOS-TASK-TAG-VALUE-V1\0" + tag.encode("ascii")).digest(),
                tag,
            ),
        )
        if len(ranked_rows) != len(ranked_tags):
            raise ValueError(f"tag pool size does not match {category} assignment count")
        tag_by_group.update(
            (row["duplicate_group_id"], tag)
            for row, tag in zip(ranked_rows, ranked_tags)
        )
    for row in selected:
        tag = tag_by_group[row["duplicate_group_id"]]
        text, rendered_target = render_candidate(
            row["family"], row["inputs"], row["template_index"], tag
        )
        if rendered_target != row["target"]:
            raise ValueError("task target changed with the selected prompt template")
        row["tag"] = tag
        row["text"] = text
        row["content_sha256"] = sha(text.encode("utf-8"))
    return selected


def build():
    examples = select_examples()
    examples.sort(
        key=lambda row: (
            SPLITS.index(row["split"]),
            row["selection_order"],
            FAMILIES.index(row["family"]),
        )
    )
    payloads = {}
    documents = []
    task_index = []
    source_id = "task006-objective-a-v4"
    for ordinal, row in enumerate(examples, 1):
        document_id = f"oa4-{ordinal:03d}"
        payload_path = f"payload/{document_id}.txt"
        payload = row["text"].encode("utf-8")
        payloads[payload_path] = payload
        documents.append(
            {
                "schema_version": 1,
                "document_id": document_id,
                "source_id": source_id,
                "source_revision": "4",
                "payload_path": payload_path,
                "content_sha256": sha(payload),
                "byte_length": len(payload),
                "encoding": "utf-8",
                "domain_labels": ["programming"],
                "split": row["split"],
                "cleaning_status": "original",
                "transformation_ids": [],
                "tokenizer_compatibility": "unassigned",
                "duplicate_group_id": row["duplicate_group_id"],
            }
        )
        answer_start = row["text"].find(row["target"])
        tag_start = row["text"].rfind(row["tag"], 0, answer_start)
        task_index.append(
            {
                "document_id": document_id,
                "split": row["split"],
                "family": row["family"],
                "inputs": row["inputs"],
                "target": row["target"],
                "tag": row["tag"],
                "template_index": row["template_index"],
                "operand_decimal_digits": row["integer_decimal_digits"],
                "prompt_completion_start_byte_offset": tag_start + len(row["tag"]),
                "answer_start_byte_offset": answer_start,
                "target_end_byte_offset": answer_start + len(row["target"]),
            }
        )

    sources = [
        {
            "schema_version": 1,
            "source_id": source_id,
            "source_reference": "project-authored-objective-a-v4",
        "source_revision": "4",
            "acquired_utc_date": "2026-11-30",
            "source_sha256": sha(b"".join(payloads[path] for path in sorted(payloads))),
            "license_id": "Apache-2.0",
            "license_version": "2.0",
            "terms_reference": "LICENSE",
            "training_permission": "approved",
            "redistribution_permission": "approved",
            "redistribution_conditions": "Apache-2.0-license-and-notice",
            "transformation_history": [],
            "domain": "programming",
            "responsible_maintainer": "project-maintainers",
            "review_status": "approved",
            "reviewed_utc_date": "2026-11-30",
        }
    ]
    source_bytes = canonical(sources[0])
    document_bytes = b"".join(canonical(row) for row in documents)
    identity = sha(
        b"XYNOOS-DATASET-V1\0"
        + len(source_bytes).to_bytes(8, "big")
        + source_bytes
        + len(document_bytes).to_bytes(8, "big")
        + document_bytes
    )
    manifest = {
        "schema_version": 1,
        "dataset_id": identity,
        "dataset_version": "4",
        "tokenizer_id": "unassigned",
        "split_algorithm": "sha256-group",
        "split_version": 1,
        "split_seed": SPLIT_SEED,
        "group_key_policy": "task-input-sha256",
        "record_count": len(documents),
        "sources_sha256": sha(source_bytes),
        "documents_sha256": sha(document_bytes),
    }
    manifest_bytes = canonical(manifest)

    train_rows = [row for row in documents if row["split"] == "train"]
    train_manifest = b"".join(canonical(row) for row in train_rows)
    merges = TOKENIZER_ORACLE.learn(
        [payloads[row["payload_path"]] for row in train_rows], 32
    )
    if len(merges) != 32:
        raise ValueError(f"training split produced {len(merges)} BPE merges; expected 32")
    tokenizer_artifact = TOKENIZER_ORACLE.artifact(merges)
    fit_record = {
        "schema_version": 1,
        "dataset_id": identity,
        "training_split": "train",
        "training_manifest_sha256": sha(train_manifest),
        "artifact_sha256": sha(tokenizer_artifact),
        "requested_merges": 32,
        "train_records": len(train_rows),
    }
    fit_bytes = canonical(fit_record)
    token_lengths = {}
    answer_prefix_lengths = {}
    prompt_prefix_lengths = {}
    for row, task in zip(documents, task_index):
        encoded = payloads[row["payload_path"]]
        start = task["answer_start_byte_offset"]
        end = task["target_end_byte_offset"]
        target = task["target"].encode("ascii")
        if encoded.count(target) != 1 or encoded[start:end] != target:
            raise ValueError(f"task answer must appear exactly once: {task['document_id']}")
        tokens = TOKENIZER_ORACLE.encode(encoded, merges)
        prompt_end = task["prompt_completion_start_byte_offset"]
        prompt_tokens = TOKENIZER_ORACLE.encode(encoded[:prompt_end], merges)
        if tokens[: len(prompt_tokens)] != prompt_tokens:
            raise ValueError(f"generation prompt splits a BPE token: {task['document_id']}")
        answer_prefix = len(TOKENIZER_ORACLE.encode(encoded[:end], merges))
        token_lengths[row["document_id"]] = len(tokens)
        answer_prefix_lengths[row["document_id"]] = answer_prefix
        prompt_prefix_lengths[row["document_id"]] = len(prompt_tokens)
    if any(length < 1 or length > 31 for length in token_lengths.values()):
        outliers = {key: value for key, value in token_lengths.items() if not 1 <= value <= 31}
        raise ValueError(f"each task row must fit one padded 32-target window: {outliers}")
    if any(length > 32 for length in answer_prefix_lengths.values()):
        outliers = {key: value for key, value in answer_prefix_lengths.items() if value > 32}
        raise ValueError(f"the task answer must occur within the first 32 target positions: {outliers}")
    for task in task_index:
        task["payload_bpe_tokens"] = token_lengths[task["document_id"]]
        task["answer_prefix_bpe_tokens"] = answer_prefix_lengths[task["document_id"]]
        task["generation_prompt_prefix_bpe_tokens"] = prompt_prefix_lengths[task["document_id"]]

    index = {
        "schema_version": 1,
        "dataset_id": identity,
        "dataset_manifest_sha256": sha(manifest_bytes),
        "tokenizer_artifact_sha256": sha(tokenizer_artifact),
        "tokenizer_fit_record_sha256": sha(fit_bytes),
        "token_count_policy": "byte-bpe-v1 payload encoding must be 1-31 tokens; the runtime adds BOS/EOS and emits exactly one padded 32-target window; the generation prompt ends at a verified BPE boundary, and the answer ends within 32 target positions",
        "examples": task_index,
    }
    index_bytes = canonical(index)
    result = {
        "manifest.json": manifest_bytes,
        "sources.jsonl": source_bytes,
        "documents.jsonl": document_bytes,
        "tokenizer-fit.jsonl": fit_bytes,
        "tokenizer.tsv": tokenizer_artifact,
        "task-index.json": index_bytes,
        **payloads,
    }
    return result


def write(files):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path in OUTPUT.rglob("*"):
        if path.is_file():
            path.unlink()
    for relative, data in files.items():
        path = OUTPUT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    files = build()
    if args.write:
        write(files)
    else:
        actual = {
            path.relative_to(OUTPUT).as_posix(): path.read_bytes()
            for path in OUTPUT.rglob("*")
            if path.is_file()
        } if OUTPUT.is_dir() else {}
        if actual != files:
            raise SystemExit("Objective A v4 corpus differs; regenerate without --check")
    print(f"Objective A v4: {len(files)} files; {sha(files['manifest.json'])} manifest SHA-256")


if __name__ == "__main__":
    main()
