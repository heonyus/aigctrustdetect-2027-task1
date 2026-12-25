# Team dalkom: AIGCTrustDetect@COLING 2027, Shared Task 1

Source code of our second and last Phase 2 submission. The label of a text is 0 (human-written), 1 (LLM-generated) or 2 (LLM-refined). It comes from two stages, and both read one text at a time:

1. Three open base models with LoRA adapters (L, S, W) give class probabilities. Their equal mean decides.
2. If the three models are unsure about a text and it is not English, a large language model (Claude Opus 5.6, "the reader") also judges it in one API call. A formula with five fixed numbers combines both.

Our first Phase 2 file was stage 1 alone (commit `9c7bc92`). By the rule we had fixed before testing the reader, the reader was not to be used, because it made English worse. We decided after seeing this result to use it for the other languages. The method, this decision, all numbers of the check and the limits are described in [technical_report.pdf](technical_report.pdf).

| Model | Base model | Revision |
|---|---|---|
| L | [Qwen/Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) | `49e3418fbbbca6ecbdf9608b4d22e5a407081db4` |
| S | [mistralai/Ministral-3-8B-Base-2512](https://huggingface.co/mistralai/Ministral-3-8B-Base-2512) (text part) | `d4883f9b36aa2e5d775730d3fdba3d30de51a8ef` |
| W | [mistralai/Mistral-Nemo-Base-2407](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407) | `a4477a2f977929a969745b69bbd62e03043551a5` |

The reader is `claude-opus-5-6` at effort `high`, called through Claude Code 2.1.354.

This repository holds no task texts, no predictions, no model weights and no answers of the reader. The official data come from the [task page](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1).

## 1. Setup

| Step | Hardware we used | Python, PyTorch |
|---|---|---|
| Training of L and S | one NVIDIA RTX A5000 (24 GB) | PyTorch 2.8.0, CUDA 12.8 |
| Training of W, scoring of all three | two NVIDIA Tesla T4 (16 GB each) | Python 3.13, PyTorch 2.11.0, CUDA 13.0 |
| Reader, mean and archive | any CPU | Python 3.12, PyTorch 2.16.0 |

```bash
pip install -r requirements.txt
```

`transformers` 5.27.1 and `safetensors` 0.8.0 were pinned in our runs. `bitsandbytes` and `accelerate` were installed without a version number; the versions in `requirements.txt` were the newest ones on those days. The three base models need about 59 GB of disk.

The reader needs [Claude Code](https://claude.com/claude-code) 2.1.354, signed in to an account that can use `claude-opus-5-6`. The program is expected at `~/.local/bin/claude`; the variable `READER_CLI` names another place.

All commands run in the folder of this README.

## 2. Reproduce the submitted predictions

This takes about one hour on two T4 cards and 15 minutes for the reader. It needs our four adapter files. They are not in this repository; the organisers can get them on request through the contact of our registration. Their SHA-256 values are in `adapters.sha256`. In the same way they can get the complete log of the reader, with every request and every response.

```bash
mkdir -p data out
curl -L -o data/testp2.json https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json
python get_models.py
sha256sum -c adapters.sha256

# tokens of every text, each text on its own
R10_MODEL=base/L python pack.py test data/testp2.json out/test_L.npz
R10_MODEL=base/S python pack.py test data/testp2.json out/test_S.npz
R10_MODEL=base/W python pack.py test data/testp2.json out/test_W.npz
python raw_tokens.py out/test_W.npz data/testp2.json base/W

# class probabilities of the three models
python score_pipe.py base/L adapters/L/lora.pt 3068 out/test_L.npz=out/probs_L.npz
python score_pipe.py base/S adapters/S/lora.pt 3068 out/test_S.npz=out/probs_S.npz
python train_edit.py --score adapters/W/lora.pt --base base/W --p1 out/test_W.npz --out out/score_W --end $(( $(date +%s) + 7200 )) --ranks 2 --four-bit
```

The instruction of the reader contains examples from the official training texts. These texts are not in this repository; `reader/examples.py` takes them from `train.json` with fixed seeds. It needs the data preparation of section 3 up to `second/pack_second.py` (CPU, about three minutes).

```bash
# examples of the instruction -> reader/examples.json
python reader/examples.py

# the reader: list of the unsure texts that are not English, one call per text, combination with the mean of L, S and W
python reader/phase2.py zone data/testp2.json out/unsure.json out/probs_L.npz out/probs_S.npz out/score_W/probs_p1.npz
python reader/phase2.py ask out/unsure.json out/reader_phase2/answers.jsonl
python reader/phase2.py apply out/unsure.json out/reader_phase2/answers.jsonl out/probs_reader.npz out/probs_L.npz out/probs_S.npz out/score_W/probs_p1.npz

# label with the largest probability, checked prediction.json
python predict_system.py data/testp2.json system_reader.json out/final --name prediction.zip --device cpu
python make_submission.py out/final/prediction.zip technical_report.pdf https://github.com/heonyus/aigctrustdetect-2027-task1 data/testp2.json submission.zip
```

`data/testp2.json` must have the SHA-256 `755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139`. The `prediction.json` of this submission has the SHA-256 `d3222be8d92dd45e341c67811bbd9095f2e4564253bd11e572e87a0dd6493c62`. The one of our first file, from `system.json` instead of `system_reader.json` and without the reader, has `1555443f34fbbc5592166e6e5c50ea4ad36c351714d6a54471c6009a4bca8222`.

- With our stored probabilities and our log of the reader, everything after `phase2.py ask` is exact.
- The scoring of the three models runs in half precision on the GPU, so another card or library version can change a close call.
- A new call of the reader gives other numbers for the same text. The first valid answer counts; a refusal is not asked again, and such a text keeps the label of the three models. `ask` can be started again after a stop and goes on with the texts that have no answer yet.
- `reader.py` calls the program with an empty working folder, without tools, settings or memory, and writes the complete request and response of every call to `raw/` beside the answers. The program adds the mail address of the account to a request, so this folder should not be published.

## 3. Train the three models

Only `train.json` is used for training. `testp1.json` is only scored; the scripts of S and W ask for it because they also wrote our Phase 1 predictions, and they count its tokens to reserve the time for that.

```bash
mkdir -p data out
curl -L -o data/train.json https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json
curl -L -o data/testp1.json https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase1-v1/testp1.json
python get_models.py

# split by group: 15,200 training, 1,600 dev, 2,400 holdout groups; subjects of the groups (only the check in section 4 uses them)
python split.py
python split_code.py
python reader/topics.py

# L: tokens, edit share, marker-free copies; training; dev texts over 767 tokens read whole
R10_MODEL=base/L python pack.py train data/train.json out/train_q.npz
python train_llm.py --mode fold --data out/train_q.npz --model base/L --window 767 --micro 2 --accum 8 --eval-bs 16 --gc-layers 9 --out run_m8
python score_long.py run_m8 base/L run_m8/probs_devlong.npz --max-minutes 60

# S: the same texts with its own tokenizer; training, then dev and Phase 1
mkdir -p second/tok && cp base/S/*.json second/tok/
python second/pack_second.py
python train_second.py --end $(( $(date +%s) + 6*3600 )) --out run_s --base base/S --data out/s_data.npz --p1 out/s_p1.npz --members .

# W: word labels; first session with one word head, second session with two
python prep_kaggle.py base/W 4
python train_dd.py --end $(( $(date +%s) + 41880 )) --out run_w1 --base base/W --data out/w_data.npz --words out/w_labels.npz --p1 out/w_p1.npz --ranks 2 --four-bit --part --test-groups 12138
python word/pack_edits.py base/W out/w_data.npz out/w_labels.npz out/w_edits.npz 4
python train_edit.py --end $(( $(date +%s) + 25080 )) --out run_w --base base/W --data out/w_data.npz --words out/w_labels.npz --p1 out/w_p1.npz --edits out/w_edits.npz --edit-weight 1 --edit-lr 10 --also 400 --ranks 2 --four-bit --resume run_w1/ckpt.pt
```

The adapters are then `run_m8/lora.pt` (L), `run_s/lora.pt` (S) and `run_w/lora.pt` with `run_w/edit.pt` (W).

New training gives similar, not identical weights. Besides the usual differences between GPUs, the clock was part of our runs:

- `--end` is the time (in epoch seconds) at which a script must be finished. The scripts of S and W measure their speed and use as many training groups as fit. In our runs these were 13,706 groups for S and 12,138 for W. For W the option `--test-groups 12138` fixes this number.
- The first session of S was lost at about step 1,790. We went on from the weights saved at step 1,569 with a new optimizer state (`--warm <weights> --warm-groups 13706`), and that session ended at its time limit at step 2,091 of 2,477.
- W stopped after step 1,638 of 2,189 at the end of its first session and went on in the second one.

## 4. The check of the reader

The rule for the use of the reader was fixed before its first call on a training text, and the check was looked at once. It uses official training texts that the scoring models had not seen.

```bash
# how often the features behind our fixed rules occur in train.json: language tag, new words in refined texts, markers
python reader/train_statistics.py

# two detectors that never saw Portuguese, Arabic and one subject of every other language
python get_models.py --check
R10_MODEL=base/E python pack.py train data/train.json out/train_e.npz
python train.py --mode fold --data out/train_e.npz --model base/E --window 510 --epochs 2 --lr 1e-5 --micro 16 --accum 1 --seed 2027 --drop-langs pt,ar --drop-topic --out run_shift
python train_llm.py --mode fold --data out/train_q.npz --model base/Q --window 767 --micro 4 --accum 4 --no-gc --drop-langs pt,ar --drop-topic --out run_e3

# texts on which the detectors are unsure, by language, and how many of them they get wrong -> reader/lists/
python reader/l_dev.py run_m8
python reader/weigh.py lists

# examples of the instruction, as in section 2
python reader/examples.py

# choice between two versions of the instruction, then the check -> reader/pilot.json, reader/check.json, reader/weights.json
python reader/reader.py ask reader/lists/pilot.json out/reader/pilot_plain.jsonl plain
python reader/reader.py ask reader/lists/pilot.json out/reader/pilot_examples.jsonl examples
python reader/weigh.py pilot out/reader
python reader/reader.py ask reader/lists/check.json out/reader/check_examples.jsonl examples
python reader/weigh.py check out/reader

# the same numbers if English texts keep the label of the detectors
python reader/phase2.py recheck out/reader
```

Our own results are in `reader/results/`. In `check.json` the condition `no_language_more_than_two_worse` is false, so `go` is false: by the rule the reader was not to be used. `reader/weights_phase2.json` holds the same five numbers as `reader/results/weights.json`, with our later decision.

## 5. Files

| File | Content |
|---|---|
| `common.py`, `lang.py` | paths, hashes of the official files, metrics; rule-based language tag of one text (for the reader and for reports; the three models never see it) |
| `split.py`, `split_code.py` | split by group, exact duplicates kept out of dev and holdout |
| `pack.py`, `raw_tokens.py` | tokens per text, edit share, marker-free copies of the training texts |
| `train.py` | shared data class and windows. Its own training of an encoder is only used in the check of the reader |
| `train_llm.py`, `score_long.py` | model class with LoRA, training of L |
| `second/pack_second.py`, `train_second.py`, `decide_s.py` | data, training and dev check of S |
| `prep_kaggle.py`, `word/` | data of W, word labels from the official text pairs |
| `word_model.py`, `edit_model.py`, `train_dd.py`, `train_edit.py` | model with word heads, training of W, scoring of W |
| `score_pipe.py`, `t4.py` | scoring of L and S on two cards, attention kernel for T4 |
| `predict_system.py`, `make_zip.py`, `system.json` | equal mean, labels, checks of `prediction.json` |
| `reader/reader.py` | the reader: instruction, one call per text, complete log |
| `reader/examples.py`, `reader/topics.py`, `topic_holdout.json` | examples of the instruction; subjects of the training groups and the ones left out in the check |
| `reader/weigh.py`, `reader/l_dev.py`, `reader/results/` | when the models are unsure, how the reader counts there, the check and its results |
| `reader/phase2.py`, `reader/weights_phase2.json`, `system_reader.json` | the reader in Phase 2 with its fixed numbers |
| `reader/train_statistics.py` | how often the features behind our fixed rules occur in the training texts |
| `get_models.py`, `make_submission.py` | download of the base models, the archive with three files |

In the code, `polished` means LLM-refined (label 2), `extent` is the edit share, and `P1` or `p1` is the test file to score, also for Phase 2.

The scripts that scored Phase 2 and called the reader are the ones that ran, except for edited comments and the places of files. `reader/l_dev.py` and `reader/train_statistics.py` were written for this repository. Three training scripts were extended after they had trained: the version of `train_llm.py` that trained L did not have the start token for Mistral models (L does not use it), the first version of `train_second.py` did not have the options `--warm*` and did not store the optimizer state, and the first version of `train_dd.py` did not store the raw word scores.
