# Hugging Face release checklist (v0.1 preview)

Nothing has been uploaded. `scripts/hf/upload.py` is a dry run unless it gets `--yes`.

## Before uploading

1. **Repository names.** The defaults are `hsilvosa/feishengmt` and `hsilvosa/feishengmt-GGUF`. Change them with
   `--model-repo` / `--gguf-repo` when running `prepare_release.py` (the cards are filled from these values).
2. **Visibility.** `upload.py --yes` creates private repositories. Make them public from the Hub settings after testing.
3. The training dataset is not uploaded and must not be.

## Steps

```bash
# 1. Build the upload folders (hard links, no copy of the 3.6 GB weights when on the same volume)
python scripts/hf/prepare_release.py --merged work/merged_model --adapter work/ft_gloss \
    --gguf work/feishengmt-Q4_K_M.gguf --model-repo USER/NAME

# 2. Review dist/model/README.md, dist/gguf/README.md and the file lists
python scripts/hf/upload.py                 # dry run: file list + pre-flight checks, no network

# 3. Upload as private repositories (needs HF_TOKEN or `huggingface-cli login`)
python scripts/hf/upload.py --yes

# 4. Download from the Hub into a clean directory and run the snippets in the two cards
# 5. Make the repositories public
```

## What the pre-flight checks

Card present and without unfilled placeholders, `license: apache-2.0`, `LICENSE` and `NOTICE` (crediting Tencent)
present, the card names the base model, the pipeline and glossary ship with each repository, and no document contains a
long run of Chinese text (guard against corpus passages). They do not review the content for accuracy; read the cards.

## Verified

* The merged checkpoint loads without remote code and gives, through `webnovel_mt`, the same translation as the GGUF on a
  test text (both run from the `dist/` folders, not from the development environment).
* The GGUF was served with `llama-server` build 10615 only.
