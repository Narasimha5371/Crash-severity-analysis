# Comparative Vision Architecture Benchmark: Crash Severity Analysis

## Overview
Performance comparison across four vision architectures trained on crash media and NHTSA-aligned severity labels:

| model_name   | accuracy   | macro_f1   | weighted_f1   | precision   | recall   |   stopped_epoch |   total_time_seconds |
|:-------------|:-----------|:-----------|:--------------|:------------|:---------|----------------:|---------------------:|
| cnn          | 82.66%     | 82.51%     | 82.76%        | 82.64%      | 82.53%   |              12 |                644.4 |
| vit          | 78.9%      | 78.71%     | 79.07%        | 78.99%      | 78.62%   |              12 |                659.4 |
| swin         | 88.15%     | 88.07%     | 88.24%        | 88.16%      | 88.1%    |              10 |                589.8 |
| maxvit       | 85.55%     | 85.43%     | 85.68%        | 85.58%      | 85.45%   |              10 |                683   |


## Confusion Matrices
![Confusion Matrices](figures/confusion_matrices.png)
