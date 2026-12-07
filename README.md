\## Assignment 5: From Generation to Reasoning



\### Module 9: Supervised Fine-Tuning



Fine-tuned a pretrained GPT-2 model on 100 examples from the SQuAD dataset for question answering. The model was trained for one epoch on CPU, with a final average training loss of 1.8059.



\### Reinforcement Learning Post-Training



Used the REINFORCE algorithm to post-train the fine-tuned GPT-2 model. The target response format was exactly two words. The reward function encouraged the desired response length while also considering answer correctness.



The model was trained on 150 examples and evaluated on 30 separate validation examples. Both datasets were filtered to include questions with two-word reference answers.



\### Results



| Metric | Before RL | After RL |

|---|---:|---:|

| Average reward | 1.7444 | 1.2348 |

| Format success rate | 43.3% | 43.3% |

| Average answer F1 score | 0.2889 | 0.3007 |



The answer F1 score improved slightly after reinforcement learning, while the format success rate remained unchanged. The average reward decreased. These results suggest that the current reward function and training configuration were not sufficient to consistently improve the desired response format.



\### How to Run



```bash

uv sync

uv run python train\_llm.py

uv run python train\_rl.py

```



The trained models are saved in the checkpoints directory, and the evaluation results are saved in `rl\_results.json`.

