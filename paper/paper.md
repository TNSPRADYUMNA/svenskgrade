# SvenskGrade: Compact Swedish Grammaticality Scoring

## 1. Approach

We adapt KBLab's Swedish ELECTRA-small discriminator [1,2] into a single-logit sequence scorer with 16,083,841 parameters. The score is sigmoid(logit). This compact native-Swedish encoder was chosen for CPU feasibility and a substantially smaller model than the 1.3B-parameter ceiling; it is not assumed to outperform larger encoders. A lexical TF-IDF/Ridge baseline provides a simpler alternative. No task-specific model from another submission is reused.

## 2. Data and targets

The source is DaLAJ-GED-SuperLim 2.0 [3], containing learner sentences, expert corrections and coursebook examples, licensed CC BY 4.0. We normalize Unicode/whitespace, join identical texts and recoverable corrected variants into groups, remove conflicting labels, and purge lower-priority records when a related group occurs in validation or test. Retained records keep their original partition. Learner background metadata is omitted. Correct/incorrect annotations map to heuristic targets 0.95/0.35; these are not independently graded human scores.

## 3. Training and reproducibility

We freeze the embeddings and first six of twelve encoder blocks and fine-tune the upper blocks and new scoring head. AdamW uses learning rate 3e-5, weight decay 0.01, 10% warm-up and cosine decay, three epochs, batch size 24, gradient clipping at 1.0 and seed 2026. Soft-target binary cross entropy is combined with a 0.1-weight, 0.5-margin ranking term for different-score variants sharing a batch group. The best epoch is selected by validation ROC-AUC (epoch 3). Source revisions, dependency versions, data hashes and selection fingerprints are recorded.

## 4. Experiments

We compare a character-ngram TF-IDF/Ridge baseline (3-5 character ngrams; alpha 10) with the adapted encoder on identical selected training data. The organizer's 120-example public test is downloaded and scored only after checkpoint selection is frozen. The unmodified organizer evaluate.py invokes our required predict.py interface and includes imports, model loading, tokenization and inference in its timing. No private-test result is available.

## 5. Speed and passage handling

On Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (Windows-10-10.0.26300-SP0), using CPU FP32, four PyTorch threads and inference batches of 32, the organizer reported 13.0 seconds and 555 samples/minute for its 120 inputs. Its printed seconds are rounded to 0.1 s. Longer inputs are fully covered by 128-token windows with overlap 32. Scores combine 0.75 times the window mean and 0.25 times the minimum. This fixed rule limits dilution of local errors; it is not tuned on the organizer test. Hardware differs from the published starter baseline, so their speeds are not directly comparable.

## 6. Limitations and error analysis

Binary annotations cannot establish fine-grained score calibration. Lexical/source cues, rare names, valid unusual constructions, and spelling or punctuation can be confused with grammar. Noisy training-only corruptions may create false negatives. Correction grouping is limited by recoverable source annotations, and exact matching does not remove all semantic overlap. One training seed and a small organizer public test limit confidence in generalization. A DaLAJ example labeled good (target 0.95) received 0.33: &quot;Jag tror ge att det skulle vara bra för oss att pengar men jag tror att det blir bättre för er att vi köper en present.&quot;. A DaLAJ example labeled good (target 0.95) received 0.33: &quot;Därmed blev jobbet försörjningen och allt svårare att klara blev sig.&quot;.

## References

[1] KBLab / National Library of Sweden. Swedish ELECTRA-small discriminator. Pinned revision fe42404c3238a1fccb8e8d8119f3721eb4ac7792. https://huggingface.co/KBLab/electra-small-swedish-cased-discriminator

[2] Clark, K., Luong, M.-T., Le, Q. V., and Manning, C. D. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. https://arxiv.org/abs/2003.10555

[3] Volodina, E., Ali Mohammed, Y., Berdicevskis, A., Bouma, G., and Öhman, J. (2023). DaLAJ-GED: a dataset for Grammatical Error Detection tasks on Swedish. NLP4CALL, 94-101. https://aclanthology.org/2023.nlp4call-1.11/ . Dataset release: https://doi.org/10.23695/kxvz-tx42 (CC BY 4.0).

[4] Malmsten, M., Börjeson, L., and Haffenden, C. (2020). Playing with Words at the National Library of Sweden - Making a Swedish BERT. https://arxiv.org/abs/2007.01658

[5] AI Sweden assignment and public evaluation interface. https://github.com/nicher92/swedish_correctness_classifier . Revision a3f4f81b16694473f528975f20939e4ca586c88a.