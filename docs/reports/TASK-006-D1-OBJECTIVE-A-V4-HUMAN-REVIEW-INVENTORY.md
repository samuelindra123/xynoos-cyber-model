# Objective A v4 — Human Quality Review Inventory

**Review state:** pending; this inventory is not a human quality review and does not approve training.

## Scope

Synthetic parity classification only: the prompt asks whether an integer from 0 through 255 is even or odd. Training and validation use disjoint prompt templates; the public test split is diagnostic only and must not be used for model selection. The task does not evaluate cybersecurity competence.

| Dataset identity | SHA-256 / count |
|---|---|
| Dataset ID | `c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523` |
| Manifest | `83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1` |
| Task index | `5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e` |
| Records | 64 (40 train, 12 validation, 12 public test) |

## Row inventory

Each payload below is copied from the manifest-bound record. Review the exact prompt wording, integer, template, tag, and expected label. A passing hash/integrity audit is not evidence that a person judged the examples clear or correct.

| Record | Split | Template | Integer | Tag | Expected | Exact payload |
|---|---|---:|---:|---|---|---|
| `oa4-001` | train | `0` | `4` | `x` | `even` | `parity2(4) case x=even` |
| `oa4-002` | train | `1` | `48` | `m` | `even` | `parity2:48 case m=even` |
| `oa4-003` | train | `2` | `102` | `d` | `even` | `parity2 102 case d=even` |
| `oa4-004` | train | `3` | `145` | `g` | `odd` | `parity2[145] case g=odd` |
| `oa4-005` | train | `0` | `9` | `y` | `odd` | `parity2(9) case y=odd` |
| `oa4-006` | train | `1` | `47` | `f` | `odd` | `parity2:47 case f=odd` |
| `oa4-007` | train | `2` | `179` | `u` | `odd` | `parity2 179 case u=odd` |
| `oa4-008` | train | `3` | `192` | `r` | `even` | `parity2[192] case r=even` |
| `oa4-009` | train | `0` | `38` | `1` | `even` | `parity2(38) case 1=even` |
| `oa4-010` | train | `1` | `240` | `8` | `even` | `parity2:240 case 8=even` |
| `oa4-011` | train | `2` | `110` | `9` | `even` | `parity2 110 case 9=even` |
| `oa4-012` | train | `3` | `227` | `*` | `odd` | `parity2[227] case *=odd` |
| `oa4-013` | train | `0` | `37` | `6` | `odd` | `parity2(37) case 6=odd` |
| `oa4-014` | train | `1` | `199` | `0` | `odd` | `parity2:199 case 0=odd` |
| `oa4-015` | train | `2` | `247` | `7` | `odd` | `parity2 247 case 7=odd` |
| `oa4-016` | train | `3` | `198` | `\`` | `even` | `parity2[198] case \`=even` |
| `oa4-017` | train | `0` | `60` | `!` | `even` | `parity2(60) case !=even` |
| `oa4-018` | train | `1` | `40` | `{` | `even` | `parity2:40 case {=even` |
| `oa4-019` | train | `2` | `58` | `a` | `even` | `parity2 58 case a=even` |
| `oa4-020` | train | `3` | `43` | `(` | `odd` | `parity2[43] case (=odd` |
| `oa4-021` | train | `0` | `27` | `~` | `odd` | `parity2(27) case ~=odd` |
| `oa4-022` | train | `1` | `13` | `^` | `odd` | `parity2:13 case ^=odd` |
| `oa4-023` | train | `2` | `53` | `e` | `odd` | `parity2 53 case e=odd` |
| `oa4-024` | train | `3` | `98` | `k` | `even` | `parity2[98] case k=even` |
| `oa4-025` | train | `0` | `232` | `\` | `even` | `parity2(232) case \=even` |
| `oa4-026` | train | `1` | `96` | `i` | `even` | `parity2:96 case i=even` |
| `oa4-027` | train | `2` | `42` | `+` | `even` | `parity2 42 case +=even` |
| `oa4-028` | train | `3` | `29` | `h` | `odd` | `parity2[29] case h=odd` |
| `oa4-029` | train | `0` | `237` | `_` | `odd` | `parity2(237) case _=odd` |
| `oa4-030` | train | `1` | `91` | `v` | `odd` | `parity2:91 case v=odd` |
| `oa4-031` | train | `2` | `99` | `}` | `odd` | `parity2 99 case }=odd` |
| `oa4-032` | train | `3` | `22` | `n` | `even` | `parity2[22] case n=even` |
| `oa4-033` | train | `0` | `150` | `w` | `even` | `parity2(150) case w=even` |
| `oa4-034` | train | `1` | `132` | `'` | `even` | `parity2:132 case '=even` |
| `oa4-035` | train | `2` | `26` | `@` | `even` | `parity2 26 case @=even` |
| `oa4-036` | train | `3` | `41` | `l` | `odd` | `parity2[41] case l=odd` |
| `oa4-037` | train | `0` | `109` | `s` | `odd` | `parity2(109) case s=odd` |
| `oa4-038` | train | `1` | `101` | `?` | `odd` | `parity2:101 case ?=odd` |
| `oa4-039` | train | `2` | `81` | `)` | `odd` | `parity2 81 case )=odd` |
| `oa4-040` | train | `3` | `14` | `\|` | `even` | `parity2[14] case \|=even` |
| `oa4-041` | validation | `4` | `2` | `o` | `even` | `parity(2) id o=even` |
| `oa4-042` | validation | `5` | `20` | `/` | `even` | `parity-case[20] id /=even` |
| `oa4-043` | validation | `4` | `85` | `<` | `odd` | `parity(85) id <=odd` |
| `oa4-044` | validation | `5` | `7` | `b` | `odd` | `parity-case[7] id b=odd` |
| `oa4-045` | validation | `4` | `16` | `%` | `even` | `parity(16) id %=even` |
| `oa4-046` | validation | `5` | `194` | `q` | `even` | `parity-case[194] id q=even` |
| `oa4-047` | validation | `4` | `113` | `4` | `odd` | `parity(113) id 4=odd` |
| `oa4-048` | validation | `5` | `39` | `$` | `odd` | `parity-case[39] id $=odd` |
| `oa4-049` | validation | `4` | `116` | `2` | `even` | `parity(116) id 2=even` |
| `oa4-050` | validation | `5` | `202` | `"` | `even` | `parity-case[202] id "=even` |
| `oa4-051` | validation | `4` | `155` | `c` | `odd` | `parity(155) id c=odd` |
| `oa4-052` | validation | `5` | `203` | `#` | `odd` | `parity-case[203] id #=odd` |
| `oa4-053` | test | `6` | `0` | `t` | `even` | `P=parity2(0) case t=even` |
| `oa4-054` | test | `7` | `8` | `&` | `even` | `parity2 n=8 case &=even` |
| `oa4-055` | test | `6` | `3` | `]` | `odd` | `P=parity2(3) case ]=odd` |
| `oa4-056` | test | `7` | `5` | `p` | `odd` | `parity2 n=5 case p=odd` |
| `oa4-057` | test | `6` | `62` | `;` | `even` | `P=parity2(62) case ;=even` |
| `oa4-058` | test | `7` | `28` | `j` | `even` | `parity2 n=28 case j=even` |
| `oa4-059` | test | `6` | `51` | `z` | `odd` | `P=parity2(51) case z=odd` |
| `oa4-060` | test | `7` | `61` | `,` | `odd` | `parity2 n=61 case ,=odd` |
| `oa4-061` | test | `6` | `218` | `5` | `even` | `P=parity2(218) case 5=even` |
| `oa4-062` | test | `7` | `136` | `[` | `even` | `parity2 n=136 case [=even` |
| `oa4-063` | test | `6` | `115` | `3` | `odd` | `P=parity2(115) case 3=odd` |
| `oa4-064` | test | `7` | `181` | `.` | `odd` | `parity2 n=181 case .=odd` |

## Human review decision

- Reviewer: pending
- Review date: pending
- Verdict: pending
- Rows requiring correction or clarification: pending
- Training gate: **closed until the required human quality review and owner acceptance are recorded**.
