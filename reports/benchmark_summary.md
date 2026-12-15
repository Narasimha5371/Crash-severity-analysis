# Comparative Vision Architecture Benchmark: Crash Severity Analysis

## Overview
Performance and carbon efficiency comparison across four vision architectures trained on multimodal crash representations derived from NHTSA records and crash media:

| model_name   | accuracy   | macro_f1   | weighted_f1   | precision   | recall   |   stopped_epoch |   total_time_seconds |   total_energy_kwh |   co2_grams |   carbon_efficiency |
|:-------------|:-----------|:-----------|:--------------|:------------|:---------|----------------:|---------------------:|-------------------:|------------:|--------------------:|
| cnn          | 82.66%     | 82.51%     | 82.76%        | 82.64%      | 82.53%   |              12 |                644.4 |           0.008171 |        5.83 |              141.53 |
| vit          | 78.9%      | 78.71%     | 79.07%        | 78.99%      | 78.62%   |              12 |                659.4 |           0.008345 |        5.95 |              132.19 |
| swin         | 88.15%     | 88.07%     | 88.24%        | 88.16%      | 88.1%    |              10 |                589.8 |           0.008799 |        6.28 |              140.31 |
| maxvit       | 85.55%     | 85.43%     | 85.68%        | 85.58%      | 85.45%   |              10 |                683   |           0.011075 |        7.9  |              108.13 |


## Confusion Matrices
![Confusion Matrices](figures/confusion_matrices.png)
