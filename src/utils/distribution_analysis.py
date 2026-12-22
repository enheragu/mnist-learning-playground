#!/usr/bin/env python3
# encoding: utf-8

import numpy as np
from scipy.stats import norm, gamma, shapiro, kurtosis, skew

from utils.log_utils import log, logTable


# Both amplitudes span from percentile 0.1 to percentile 99.9, an interval that covers 99.8% of the distribution
def normal_amplitude(data):
    mean = np.mean(data)
    std = np.std(data)

    percentile_0_1 = norm.ppf(0.001, loc=mean, scale=std)
    percentile_99_9 = norm.ppf(0.999, loc=mean, scale=std)
    return percentile_99_9 - percentile_0_1


def gamma_amplitude(data):
    data_array = np.asarray(data, dtype=float)
    positive_data = data_array[np.isfinite(data_array) & (data_array > 0)]

    if positive_data.size < data_array.size:
        log(f"[gamma_amplitude] The gamma fit leaves out {data_array.size - positive_data.size} non-positive values")

    if positive_data.size < 2:
        return 0.0

    k, loc, scale = gamma.fit(positive_data, floc=0)

    percentile_0_1 = gamma.ppf(0.001, k, loc, scale)
    percentile_99_9 = gamma.ppf(0.999, k, loc, scale)
    return percentile_99_9 - percentile_0_1


def shapiroPvalueWithoutTies(data, n_repeats=20000, seed=0):
    """
        Shapiro-Wilk p-value of data that only takes discrete values, where the ties alone can make the test reject (the
        accuracy moves in steps of 0.01 points with 10,000 test images). Adds uniform noise of half the resolution and
        returns the median p-value of n_repeats draws. It has its own generator, so the global random state is untouched.
        With 200 draws the median of the main runs moved by about 0.01 from one seed to another; 20,000 draws (about
        11 s for 400 runs) leave its second figure stable, although a value close to a rounding boundary can still
        depend on the seed.
    """
    data_array = np.asarray(data, dtype=float)
    unique_values = np.unique(np.round(data_array, 9))
    if unique_values.size == data_array.size:
        return shapiro(data_array).pvalue

    half_step = np.min(np.diff(unique_values)) / 2
    rng = np.random.default_rng(seed)
    p_values = [shapiro(data_array + rng.uniform(-half_step, half_step, data_array.size)).pvalue for _ in range(n_repeats)]
    return float(np.median(p_values))


def formatPvalue(p_value):
    return f"{p_value:.4f}" if p_value >= 1e-4 else f"{p_value:.1e}"


def formatPvalueWithoutTies(p_value):
    # Two significant figures: even with 20,000 noise draws, the third one changes with the seed
    return f"{p_value:#.2g}"


def normalityTest(metrics_data,
                  metric='accuracy',
                  title_tag='',
                  analysis_path='./analysis_results/distributions',
                  unit_multiplier=100):
    metric_data = {}
    log("Data available is:")
    for model, data in metrics_data.items():
        metric_data[model] = [entry[metric] * unit_multiplier for entry in metrics_data[model].values()]

    row_data = [['Model', 'Median (%)', 'Mean (%)', 'Standard deviation (%)', 'Skewness', 'Kurtosis (Fisher)', 'Shapiro-Wilk: W', 'Shapiro-Wilk: p-value', 'Shapiro-Wilk: p-value without ties']]
    for model_name, data in metric_data.items():
        statistic, p_value = shapiro(data)
        kurt = kurtosis(data, fisher=True)
        row_data.append([
            f"{model_name} (n={len(data)})",
            f"{np.median(data):.3f}",
            f"{np.mean(data):.3f}",
            f"{np.std(data, ddof=1):.3f}",
            f"{skew(data):.3f}",
            f"{kurt:.4f}",
            f"{statistic:.4f}",
            formatPvalue(p_value),
            formatPvalueWithoutTies(shapiroPvalueWithoutTies(data)),
        ])

    log(f"\nSummary Table of {metric.title()} Shapiro-Wilk normality test:")
    title_suffix = "" if title_tag == '' else f" {title_tag.replace('_', ' ').title()}"
    logTable(
        row_data,
        f"{analysis_path}/tables",
        f"{metric.title()} Normality test{title_suffix}",
        colalign=['left'] + ['right'] * 8,
        keep_strings=[len(row_data[0]) - 1]  # the two figures of the p-value without ties, trailing zeros included
    )


def maxAmplitude(metrics_data,
                 metric='accuracy',
                 unit=' (%)',
                 unit_multiplier=100,
                 format='.3f',
                 amplitude_function=normal_amplitude,
                 title_tag='',
                 analysis_path='./analysis_results/distributions'):
    metric_data = {}
    log("Data available is:")
    for model, data in metrics_data.items():
        metric_data[model] = [entry[metric] * unit_multiplier for entry in metrics_data[model].values()]

    row_data = [['Model', f'mean{unit}', f'min{unit}', f'max{unit}', f'Data Amplitude{unit}', f'Amplitude 99.8% Interval Distribution{unit}']]
    sortable_rows = []
    for model_name, data in metric_data.items():
        data_array = np.asarray(data, dtype=float)
        finite_data = data_array[np.isfinite(data_array)]

        if finite_data.size == 0:
            amplitude_distribution = 0.0
            data_amplitude = 0.0
            mean_value = 0.0
            min_value = 0.0
            max_value = 0.0
        else:
            data_amplitude = float(np.max(finite_data) - np.min(finite_data))
            mean_value = float(np.mean(finite_data))
            min_value = float(np.min(finite_data))
            max_value = float(np.max(finite_data))
            try:
                amplitude_distribution = float(amplitude_function(finite_data))
                if not np.isfinite(amplitude_distribution):
                    amplitude_distribution = data_amplitude
            except Exception:
                amplitude_distribution = data_amplitude

        row = [
            f"{model_name} (n={len(data)})",
            f"{mean_value:{format}}",
            f"{min_value:{format}}",
            f"{max_value:{format}}",
            f"{data_amplitude:{format}}",
            f"{amplitude_distribution:{format}}",
        ]
        sortable_rows.append((data_amplitude, row))

    for _, row in sorted(sortable_rows, key=lambda item: item[0], reverse=True):
        row_data.append(row)

    log(f"\nSummary {metric.title()} max amplitude:")
    logTable(
        row_data,
        f"{analysis_path}/tables",
        f"{metric.title()} Max amplitude {title_tag.replace('_', ' ').title()}",
        colalign=['left', 'right', 'right', 'right', 'right', 'right']
    )


def count_trials(metrics_data,
                 title_tag='',
                 analysis_path='./analysis_results/distributions'):
    row_data = [['Model', 'N']]
    for model_name, data in metrics_data.items():
        row_data.append([model_name, len(data)])

    log("\nTrials on each model:")
    logTable(
        row_data,
        f"{analysis_path}/tables",
        f"N trials on each model {title_tag.replace('_', ' ').title()}"
    )
