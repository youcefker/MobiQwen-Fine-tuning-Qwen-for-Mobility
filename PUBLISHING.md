# Publishing this repository (delete this file after the first push)

1. On GitHub, create an **empty** public repository named `mobiqwen` (no README, no licence: they are already here).
2. In this folder:

```bash
git init
git add .
git commit -m "MobiQwen: SFT and GRPO post-training of Qwen2.5-0.5B for mobility tasks"
git branch -M main
git remote add origin https://github.com/youcefker/mobiqwen.git
git push -u origin main
```

3. On the repository page, click the gear next to **About** and add:
   - Description: *Post-training a 0.5B LLM for mobility: tool-call planning with SFT, next-place prediction with GRPO*
   - Topics: `llm`, `fine-tuning`, `lora`, `grpo`, `reinforcement-learning`, `qwen`, `trl`, `tool-calling`, `mobility`, `next-poi-prediction`
4. Open each notebook's **Open in Colab** badge once to check the links work (they use `youcefker/mobiqwen`;
   if your GitHub username is different, replace it in the README and in the first cell of each notebook).
5. Pin the repository on your GitHub profile and add its link to your CV and LinkedIn.
