# WangchanThaiInstruct

[**🤗 Dataset**](https://huggingface.co/datasets/airesearch/WangchanThaiInstruct) | [**📖 Paper**](https://arxiv.org/pdf/2508.15239)

This repo contains the official evaluation code and dataset for the paper [WangchanThaiInstruct: An instruction-following Dataset for
Culture-Aware, Multitask, and Multi-domain Evaluation in Thai](https://arxiv.org/pdf/2508.15239)

## Evaluation
We recommend using [uv](https://docs.astral.sh/uv/getting-started/installation/) for dependency management

```bash
# Install uv
wget -qO- https://astral.sh/uv/install.sh | sh
# Clone repo
git clone git@github.com:pumetu/WangchanThaiInstruct.git
cd WangchanThaiInstruct
uv run main.py --model_name_or_path $MODEL
```
By default we utilize `gpt-4o-2024-11-20` as the judge model, to change the judge model you can pass in `--judge_model $DESIRED_JUDGE_MODEL`. For hybrid reasoning models, please turn on the `--thinking` flag and
update the sampling parameters to your preferred values as the default parameters may not be well suited for reasoning models.

## Citation

If you find our work helpful for your research, please consider giving a star ⭐ and citation 📝
```bibtex
@inproceedings{limkonchotiwat2025thaiinstruct,
  title     = {WangchanThaiInstruct: An Instruction-Following Dataset for Culture-Aware, Multitask, and Multi-domain Evaluation in Thai},
  author    = {Limkonchotiwat, Peerat and Tuchinda, Pume and Lowphansirikul, Lalita and Nonesung, Surapon and Tasawong, Panuthep and Aji, Alham Fikri and Udomcharoenchaikit, Can and Nutanong, Sarana},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  year      = {2025},
  publisher = {Association for Computational Linguistics}
}
```