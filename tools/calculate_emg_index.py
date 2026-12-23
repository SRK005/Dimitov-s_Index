"""Calculate windowed Dimitrov spectral ratios from the supplied DOCX export."""
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
TAG = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'


def read_sensor(path):
    rows, values = [], []
    started = False
    with zipfile.ZipFile(path) as doc, doc.open('word/document.xml') as xml:
        for _, element in ET.iterparse(xml, events=('end',)):
            if element.tag == TAG:
                value = element.text or ''
                if not started and value == '552.0385':
                    started = True
                if started:
                    values.append(float(value))
                    if len(values) == 9:
                        rows.append((values[0], values[1], values[5]))
                        values = []
            element.clear()
    if values or not rows:
        raise ValueError('Incomplete or missing sensor rows')
    return pd.DataFrame(rows, columns=['time', 'emg1', 'emg3'])


def calculate_indices(data, fs=2000, window_seconds=2):
    times = data.time.to_numpy()
    if not np.allclose(np.diff(times), 1 / fs, atol=1e-6):
        raise ValueError('Unexpected sample spacing')
    size = int(fs * window_seconds)
    results = []
    for start in range(0, len(data) - size + 1, size):
        segment = data.iloc[start:start + size]
        row = {'sensor_time': float(segment.time.iloc[0]),
               'elapsed_seconds': float(segment.time.iloc[0] - times[0])}
        for channel in ('emg1', 'emg3'):
            freq, psd = welch(segment[channel].to_numpy(), fs=fs,
                              nperseg=1000, noverlap=500, detrend='constant')
            band = (freq >= 30) & (freq <= 450)
            f, power = freq[band], psd[band]
            m_minus1 = np.trapz(power / f, f)
            m5 = np.trapz(power * f**5, f)
            row[channel + '_fi5'] = m_minus1 / m5 if m5 > 0 else np.nan
        results.append(row)
    result = pd.DataFrame(results)
    for channel in ('emg1', 'emg3'):
        col = channel + '_fi5'
        baseline = result[col].head(5).median()
        result[channel + '_relative'] = result[col] / baseline if baseline > 0 else np.nan
    return result


if __name__ == '__main__':
    data = read_sensor(ROOT / 'last_2_39_minutes_reading.docx')
    result = calculate_indices(data)
    result.to_csv(ROOT / 'outputs/emg_dimitrov_indices.csv', index=False)
    print(f'{len(data)} samples, {len(result)} windows saved')
