# Plan: Indian Sign Language to text, from scratch

**Data:** [iSign](https://huggingface.co/datasets/Exploration-Lab/iSign) by Exploration-Lab (IIT Kanpur): 127,237 clips with English sentences.
The old model used 9,443 of them.

**Target:** the iSign paper's pose models without T5 score 0.36 and 0.77 BLEU-4. Its best pose model (T5-base) scores 1.47.

Values marked * are starting points to tune.

## A. Setup and repo
- [x] 1. Work on `fix/training-and-eval`; `main` stays unchanged
- [x] 2. Move the original files into `old/`
- [x] 3. Logic in `.py` files, short notebooks that only call it
- [x] 4. Settings in `config.py`, with a switch for each improvement
- [x] 5. Tests that run locally with fake clips
- [x] 6. `notebooks/0_understand_model.ipynb` for learning
- [x] 7. Dataset, checkpoints and tokens stay out of Git
- [ ] 8. Accept the iSign terms, save `HF_TOKEN` in Kaggle Secrets, turn on Internet

## B. Data conversion (once, Kaggle CPU)
- [ ] 9. Inspect one pose file: point count, order, missing values
- [ ] 10. Stream poses from Hugging Face without storing the 170 GB
- [ ] 11. Keep the 75 body and hand points, drop the 468 face points
- [ ] 12. Record which hands were not detected
- [ ] 13. Skip and log corrupt files, empty labels, clips with almost no detected hands
- [ ] 14. Save compact, unpadded chunks
- [ ] 15. Resume where it stopped if a session ends
- [ ] 16. Store as a private Kaggle dataset, split into several if over 20 GB
- [ ] 17. Convert about 10,000 clips first, the rest after the trial passes

## C. Split and text
- [ ] 18. Use only `iSign_v1.1.csv`
- [ ] 19. Split by video 80/10/10 and save the split permanently
- [x] 20. Clean the text and limit sentence length
- [ ] 21. Train our own tokenizer (8,000 word pieces*) on training text only (code ready, needs the split)
- [ ] 22. Mark test sentences that also appear in training
- [x] 23. Do not reuse the old `vocab.pkl` or `stats.json`

## D. Loading clips
- [x] 24. Center and scale by the shoulders
- [x] 25. Movement between frames (switch: `use_velocity`)
- [x] 26. Cap clips at 512 frames*
- [ ] 27. Batch similar lengths, pad only within each batch
- [ ] 28. Shuffle chunks and clips every epoch
- [ ] 29. Augment training clips only: shifts, scaling, speed, dropped frames

## E. Model
- [x] 30. Attention written by hand
- [x] 31. Correct padding mask
- [x] 32. Separate networks for each hand and the body (switch: `use_part_embedding`)
- [x] 33. Convolutions that make the sequence 4x shorter (switch: `use_conv_downsample`)
- [x] 34. 4 encoder and 4 decoder layers*, size 256*, 4 heads*, dropout 0.3*
- [x] 35. Shared input and output word weights

## F. Training
- [ ] 36. Learning rate warmup, then decay
- [ ] 37. Gradient clipping
- [ ] 38. Label smoothing and weight decay
- [ ] 39. Mixed precision
- [ ] 40. Fixed seed, settings saved for each run
- [ ] 41. Validate every epoch, with early stopping
- [ ] 42. Save `best.pt` and a fully resumable `last.pt`
- [ ] 43. Log loss, BLEU-4 and sample predictions
- [ ] 44. Do not clear the GPU cache after every batch

## G. Experiments, in order
- [ ] 45. Memorize 100 clips
- [ ] 46. Plain baseline on about 10,000 clips; real poses must beat shuffled poses
- [ ] 47. Add 25, 29, 32 and 33 one at a time, keep what improves validation
- [ ] 48. Try different model sizes
- [ ] 49. Pretrain the encoder by filling in hidden poses
- [ ] 50. Clip-sentence matching
- [ ] 51. Pretrain the decoder on English text
- [ ] 52. Train the best setup on all the data
- [ ] 53. Average the best checkpoints

## H. Evaluation
- [ ] 54. Generate without showing the answer, stop at `<eos>`
- [ ] 55. Compare greedy and beam search
- [ ] 56. BLEU-1 to BLEU-4, ROUGE-L, WER
- [ ] 57. Shuffled-pose test
- [ ] 58. Score unseen sentences separately
- [ ] 59. Read 50 random predictions by eye
- [ ] 60. Use the test set once, at the end, and never in pretraining
- [ ] 61. Compare with the paper (approximate: the splits may differ)

## I. Optional
- [ ] 62. Add single-word data from INCLUDE and CISLR
- [ ] 63. Demo model on INCLUDE or ISL-CSLTR
