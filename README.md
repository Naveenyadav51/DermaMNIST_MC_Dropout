# Uncertainty-Aware CNN Using Monte Carlo Dropout for Skin Lesion Classification on DermaMNIST-C

## Reproducibility

From the repository root, install dependencies and execute the experimental pipeline:

```bash
python -m pip install -r requirements.txt
python experiments.py
```

The script reads `config.yaml`, downloads the corrected dataset, trains models and saves checkpoints, predictions, metrics and figures. The completed experimental record is available in [summary.json](results/summary.json). The notebook documents the experimental workflow; the script provides an independent reproduction entry point. The dataset fingerprint and software versions are recorded in the summary to support reproducibility. Exact agreement across different hardware and software environments is not guaranteed.

## 1. Introduction

Predictions of inaccurate accuracy in their accuracy are not sufficiently accurate to make reliable predictions; predictions of accurate accuracy but uncertain may be too much effort and too much load for the clinic. MedMNIST transforms biomedical images to lightweight benchmarks for controlled experiments ( Yang et al., 2023). The spatial resolution is however decreased, thus providing a limited amount of morphological data for diagnosis. So this project does not aim to be a clinically diagnostic project; instead it is a project that explores predictive reliability.

The 7-class DermaMNIST benchmark has 10,015 dermoscopic images extracted from HAM10000. The variant corrected by Abhishek, Jain and Hamarneh (2025) was chosen since they identified lesion overlap between the original partitions, leading to the corrected variant being chosen, DermaMNIST-C. Corrected partitioning increases the independence of the evaluations, but distorts the distributions of samples as a result of which direct comparisons with published original-split scores are not possible.

The question is whether Monte Carlo (MC) Dropout works better to calibrate the CNN and reveal the errors, compared to the deterministic CNN inference. Conventional classification, dropout regularisation and stochastic inference are the three approaches that exist. This hypothesis implies a better discrimination and calibration of uncertainty, but not necessarily accuracy. It's better to make a single change to the architecture, and make a few comparisons, rather than make several changes to the architecture, and say that the difference in performance was due to one of the changes.

## 2. Methodology

Baseline is an adaption of CNN to 7 outputs and 28 × 28 input. The two convolution layers with pads produce 16 and 32 feature maps respectively, with a 3×3 convolution.The two convolutional layers with pads generates a total of 16 and 32 feature maps, respectively, using 3×3 convolution. ReLU – to add non-linearity to the system, max pooling – to decrease spatial dimensions. A 128-unit dense layer and the set of seven logits are supplied with the flattened feature. Shared Convolution is efficient in sharing local patterns, but can cause loss of clinically important information due to pooling and downsampling.

The proposed architecture is dropout applied after the dense activation. Random masking during training helps to prevent reliance upon individual features. Deterministic inference disables dropout, MC inference enables dropout and also has 30 MC forward passes that are gradient-free. Gal and Ghahramani (2016) consider the dropout based sampling to be an approximation of Bayesian inference. But the one-dropout layer and finite sampling only provides an approximation to the posterior, not the whole of it.

The prediction probability distribution is the mean of individual vectors of softmax. Predictive entropy is an approximation to disagreement uncertainty, and mutual information is simply the difference between mean sample entropy and predictive entropy. These quantities are not enough to determine clinical ambiguity and are not enough to identify all inputs that are not familiar. A systematic review by Kurz et al. 2022 indicates that there are methodological differences to evaluate the uncertainty in medical imaging, which should be explicitly evaluated for calibration and error detection, rather than assuming that the uncertainty is reliable.

The trained weights are the same in both the deterministic dropout approach and MC approach, thus separating the stochastic inference from regularisation. Experimental comparability is ensured due to the same training targets and architectures.

## 3. Experimental setup

DermaMNIST-C consists of 8215 training images, 573 images for validation and 1227 for testing. Patient-level independence was not directly verified by exact pixel (XP) hashing, which did not result in any cross-partition duplicates. Intensities of RGB were scaled to [-1, 1] without fit preprocessing and augmentation. To alleviate class imbalance, cross entropy was trained to estimate inverse square-root frequency weights for classes, but not based on the test information.

Experiments used a Tesla T4 GPU, Python 3.13.16, PyTorch 2.14.1+cu130, NumPy 2.4.6, pandas 2.2.3 and scikit-learn 1.6.1. Adam trained the model for a max of 20 epochs, with early stopping after 5 epochs of no improvement, and a batch size of 64. Validation macro F1 chose checkpoints, loss being used to break any ties. The learning rates and probably rates of dropouts were tuned sequentially with seed 42; with seed 42, 123, 2026, a number of final learning rates and dropouts were repeated.

In addition to the above mentioned validation measures, Maier-Hein et al. (2024) proposed other measures that seem to compliment the above and are applicable specifically to the problem at hand. As a consequence, macro F1, balanced accuracy and melanoma recall complement accuracy and macro one-versus-rest ROC-AUC. Multiclass brier score, negative log likelihood and ten-bin expected calibration error (ECE) are used to evaluate the quality of the probabilities. Entropy-based error-detection AUC and risk–coverage analysis are used to measure selective prediction. Rejection thresholds were obtained by entropy quantiles on a validation sample to cover 80% of data and tested unaltered on test data.

## 4. Results and discussion

### 4.1 Hyperparameter selection

Learning rates 0.0001, 0.001 and 0.01 achieved validation macro F1 scores of 0.4697, 0.5390 and 0.4621. At the selected rate of 0.001, dropout probabilities 0.2, 0.3 and 0.5 achieved 0.5583, 0.5841 and 0.5829, respectively. Consequently, 0.3 was selected. Single-seed tuning is only slightly more different from the latter configurations, limiting the extent of confidence in optimality.

![Validation hyperparameter comparison](figures/hyperparameters.png)

### 4.2 Classification performance

Mean test performance across three seeds:

| Metric | Baseline | Deterministic dropout | MC Dropout |
|---|---:|---:|---:|
| Accuracy (%) | 81.12 | 82.37 | 82.07 |
| Macro F1 | 0.5521 | 0.5581 | 0.5584 |
| ROC-AUC | 0.9421 | 0.9472 | 0.9472 |
| Melanoma recall (%) | 43.81 | 43.33 | 41.90 |
| Brier score | 0.2622 | 0.2485 | 0.2510 |
| ECE | 0.0383 | 0.0402 | 0.0528 |
| Error-detection AUC | 0.8742 | 0.8744 | 0.8751 |
| Inference (ms/image) | 0.0376 | 0.0277 | 0.2336 |

The accuracy for deterministic dropout was the highest, indicating that regularisation was the more important influence than stochastic averaging. Interestingly, the difference in macro F1 between MC Dropout and deterministic dropout is quite small at 0.0003, which is much less than the differences between their respective seed-based standard deviations of 0.0142 and 0.0177. Superiority can therefore not be demonstrated. Melanocytic nevi was included as 948 test images and had a MC recall of 91.07% while melanoma had a relatively poor MC recall of 41.90%. This difference highlights the masking of clinically significant mistakes. The number of minority-class test examples was limited to eight for Dermatofibroma. Seed variability does not reflect uncertainty among independent patient populations. Pairwise confidence intervals would give evidence.

![Normalised confusion matrices, seed 42](figures/confusion_matrices.png)

### 4.3 Calibration and selective prediction

MC Dropout's Brier score was worse than the baseline score but the Brier score was better compared to deterministic dropout. It was found that using stochastic averaging did not consistently enhance confidence reliability as indicated by its highest ECE. Probability distortion due to class weighting cannot be separated out of the total distortion, but is a possible factor. The mean value of mutual information was 0.0350, indicating that the information was stochastic but not clinically useful.

![Reliability diagram, seed 42](figures/calibration.png)

For both dropout methods, the entropy-based rejection method achieved a risk of 9.23% and 9.33% for deterministic and MC inference, respectively, and retained 78.86% of the test images. Cases deferred were not resolved. Therefore, MC inference provided only marginal selection predictive value across images, and took about 8.44 times longer per image. The recorded timings are the batched GPU execution time, and not the clinical latency or measured energy consumption.

![Risk–coverage curves, seed 42](figures/risk_coverage.png)

### 4.4 Limitations and responsible AI

The generalisability is limited due to the small validation partition, imbalance, poor resolution and lack of external validation. To ensure fairness, the present experiment does not have enough suitable demographic metadata to justify the need for a subgroup evaluation, as Daneshjou et al. (2022) showed that AI tools in dermatology performed differently on various skin tones. Only images and labels are processed, which reduces the amount of unnecessary data processed, but the public does not mean regulatory compliance. Clinician review and explicit accountability and independent validation are still required. Vasey et al. (2022) stress the need to evaluate AI decision support in a clinical context, as opposed to its retrospective performance, thus the uncertainty thresholds should not be considered as validated referral rules. The repeated inference also creates extra computational requirements that are not correlated with the results.

## 5. Conclusion and future work

The hypothesis was partly supported by the marginally better performance of MC Dropout in terms of error-detection AUC, while failing to meaningfully outperform deterministic dropout in terms of calibration and melanoma recall and prediction. For this benchmark, the simplicity of the inference approach provides a better performance–cost ratio. In the future, validation-only temperature scaling, independently tuned ensembles, higher resolution images and external lesion-disjoint testing should be explored. Without thorough evaluation of subgroups, prospective assessment and human oversight, there is no justification for the clinical adoption of a treatment.

## References

Abhishek, K., Jain, A. and Hamarneh, G. (2025) ‘Investigating the quality of DermaMNIST and Fitzpatrick17k dermatological image datasets’, *Scientific Data*, 12, 196. https://doi.org/10.1038/s41597-025-04382-5

Daneshjou, R. et al. (2022) ‘Disparities in dermatology AI performance on a diverse, curated clinical image set’, *Science Advances*, 8(32), eabq6147. https://doi.org/10.1126/sciadv.abq6147

Gal, Y. and Ghahramani, Z. (2016) ‘Dropout as a Bayesian approximation: representing model uncertainty in deep learning’, *Proceedings of the 33rd International Conference on Machine Learning*, 48, pp. 1050–1059. Author manuscript, revised 2016: https://doi.org/10.48550/arXiv.1506.02142

Kurz, A. et al. (2022) ‘Uncertainty estimation in medical image classification: systematic review’, *JMIR Medical Informatics*, 10(8), e36427. https://doi.org/10.2196/36427

Maier-Hein, L. et al. (2024) ‘Metrics reloaded: recommendations for image analysis validation’, *Nature Methods*, 21, pp. 195–212. https://doi.org/10.1038/s41592-023-02151-z

Vasey, B. et al. (2022) ‘Reporting guideline for the early-stage clinical evaluation of decision support systems driven by artificial intelligence: DECIDE-AI’, *Nature Medicine*, 28, pp. 924–933. https://doi.org/10.1038/s41591-022-01772-9

Yang, J. et al. (2023) ‘MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification’, *Scientific Data*, 10, 41. https://doi.org/10.1038/s41597-022-01721-8

## AI transparency declaration

** AITS Level 1: No AI ** Artificial Intelligence (AI) has not been used in any part of this assessment. The project development, programming, experimental investigation, data analysis, interpretation of results and written documentation have been independently completed by the author. All academic sources have been independently reviewed and appropriately acknowledged. The submitted work reflects the author's own understanding, technical knowledge, critical thinking and analytical abilities.