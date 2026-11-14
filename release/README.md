# Hugging Face release checklist (v1.1)

Three repositories: the merged model with the adapter and the pipeline, the GGUF, and the WebGPU ONNX version.
`scripts/hf/upload.py` is a dry run unless it gets `--yes`. v1.0 was uploaded as private repositories.

## Before uploading

1. **Repository names.** The defaults are `hsilvosa/feishengmt`, `hsilvosa/feishengmt-GGUF` and `hsilvosa/feishengmt-ONNX`.
   Change them with `--model-repo` / `--gguf-repo` / `--onnx-repo` when running `prepare_release.py` (the cards are
   filled from these values). The cards must not name the novels of the training corpus (the pre-flight checks it).
2. **Visibility.** `upload.py --yes` creates private repositories. Make them public from the Hub settings after testing.
3. The training dataset is not uploaded and must not be.

## Steps

```bash
# 1. Build the upload folders (hard links, no copy of the 3.6 GB weights when on the same volume)
python scripts/hf/prepare_release.py --merged work/merged_model --adapter work/ft_bwb_multi \
    --gguf work/feishengmt-Q4_K_M.gguf --onnx work/feishengmt-onnx --model-repo USER/NAME

# 2. Review the three cards (dist/*/README.md) and the file lists
python scripts/hf/upload.py                 # dry run: file list + pre-flight checks, no network

# 3. Upload as private repositories (needs HF_TOKEN or `huggingface-cli login`); a repository ends up as a mirror of
#    its folder, so files of the previous version are removed
python scripts/hf/upload.py --yes

# 4. Download from the Hub into a clean directory and run the snippets in the cards
# 5. Make the repositories public
```

## What the pre-flight checks

Card present and without unfilled placeholders, `license: apache-2.0`, `LICENSE` and `NOTICE` (crediting Tencent)
present, the card names the base model, the pipeline and glossary ship with each repository, and no document contains a
long run of Chinese text (guard against corpus passages). They do not review the content for accuracy; read the cards.

## Verified

* The merged checkpoint loads without remote code and gives, through `webnovel_mt`, the same translation as the GGUF on a
  test text (both run from the `dist/` folders, not from the development environment).
* The GGUF was served with `llama-server` build 10615 only. The ONNX version was checked in Chrome (WebGPU) by
  translating a whole chapter through the window pipeline of the website.

## Versions

Each release is also a tag of the three repositories (`v1.0`, `v1.1`, ...), so older versions stay downloadable with
`revision="v1.0"` and the site can pin the ONNX by tag. Tag the current `main` before uploading a new version, then tag
the new commit after the upload.
