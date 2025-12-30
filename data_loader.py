import os
import re
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import scipy.sparse
import cvxpy as cp

# DATA_DIR = 'data_csy'
# LABEL_CSV = 'data_csy_motion/labels_csy_train.csv'  # 假设有一份 labels.csv，格式: filename,label

DATA_DIR='data_csy_motion/data_csy_train'
LABEL_CSV='data_csy_motion/labels_csy_train.csv'

global_mean = [ 1.11424546e+07,  8.81137075e+06, 8.97224731e+06, 1.41096380e+02,
  4.12081448e+00,  1.15029864e+02, -4.11235294e+01, 4.90000000e+00,
  7.69683258e+00,  3.35555204e+03, 3.35580543e+03, 3.37119231e+03]

global_std = [2.80470677e+05, 1.07488003e+05, 1.39125865e+05, 3.36536849e+02,
 1.81396684e+02, 2.85252118e+02, 4.53420149e+01, 4.35370800e+01,
 5.88815241e+01, 8.38949907e+01, 8.21279940e+01, 8.67764937e+01]

global_min = [ 1.0594731e+07, 8.6441440e+06, 8.7537410e+06, -8.8000000e+02,
 -6.4700000e+02, -5.5000000e+02, -1.9800000e+02, -3.0200000e+02,
 -3.0100000e+02,  3.0440000e+03,  3.0620000e+03,  2.9920000e+03]

global_max = [1.1607773e+07, 9.1013270e+06, 9.3315700e+06, 6.5800000e+02, 6.0700000e+02,
 6.8100000e+02, 1.6200000e+02, 2.0000000e+02, 3.0300000e+02, 3.5240000e+03,
 3.5290000e+03, 3.5600000e+03]

def l1_trend_filter(y, vlambda=50, verbose=True):
    """
    Apply l1-trend-filtering to each channel of time series data y.

    Parameters
    ----------
    y : np.ndarray or torch.Tensor
        Time series data of shape (T, features).
    vlambda : int, default = 50
        Regularization parameter.
    verbose : bool, default = True
        Whether to print out information.
    """
    # y torch -> nparray
    if isinstance(y, torch.Tensor):
        y = y.cpu().numpy()
    T, features = y.shape
    detrended = np.zeros_like(y)
    for i in range(features):
        detrended[:, i] = l1_trend_filter_singlechannel(y[:, i], vlambda, verbose)
    return detrended

# 去趋势化函数
def l1_trend_filter_singlechannel(y, vlambda=50, verbose=True):
    """
    Apply l1-trend-filtering to time series y.

    Parameters
    ----------
    vlambda : int, default = 50
        Regularization parameter.
    verbose : bool, default = True
        Whether to print out information.
    """
    # y torch -> nparray
    if isinstance(y, torch.Tensor):
        y = y.cpu().numpy()
    n = y.size

    # Form second difference matrix
    e = np.ones((1, n))
    D = scipy.sparse.spdiags(np.vstack((e, -2*e, e)), range(3), n-2, n)

    # Solve l1 trend filtering problem
    x = cp.Variable(shape=n)
    obj = cp.Minimize(0.5 * cp.sum_squares(y - x)
                      + vlambda * cp.norm(D * x, 1))
    prob = cp.Problem(obj)

    # ECOS and SCS solvers fail to converge before the iteration limit. Use CVXOPT instead.
    prob.solve(solver=cp.CVXOPT, verbose=verbose)
    print(f'Solver status: {prob.status}')

    # Check for error.
    if prob.status != cp.OPTIMAL:
        raise Exception('Solver did not converge!')

    print(f'optimal objective value: {obj.value}')

    return x.value

# torch detrend function
def torch_detrend(data):
    """
    对每个通道进行去趋势化处理
    data: torch tensor, shape (T, features)
    """
    T, features = data.shape
    detrended_data = torch.zeros_like(data)
    x = torch.arange(T, device=data.device).unsqueeze(1)  # shape (T, 1)
    A = torch.cat([x, torch.ones((T, 1), device=data.device)], dim=1)  # shape (T, 2)
    for i in range(features):
        y = data[:, i].unsqueeze(1)  # shape (T, 1)
        m_c, _, _, _ = torch.linalg.lstsq(A, y)  # shape (2, 1)
        m = m_c[0, 0]
        c = m_c[1, 0]
        trend = m * x + c  # shape (T, 1)
        detrended_data[:, i] = (y - trend).squeeze(1)
    return detrended_data

# ===================== 集成类 =====================
class RingSessionDataset(Dataset):
    def __init__(self, data_dir, label_csv, window_size=150, step_size=50, 
                 channel_idx=None, preprocess_type="minmax"):
        self.data_dir = data_dir
        self.label_csv = label_csv
        self.window_size = window_size
        self.step_size = step_size
        self.channel_idx = channel_idx if channel_idx is not None else list(range(12))
        self.num_channels = len(self.channel_idx)
        self.preprocess_type = preprocess_type
        
        # 1. 读取标签
        labels_df = pd.read_csv(self.label_csv)
        self.labels_dict = dict(zip(labels_df['filename'], labels_df['label']))
        
        # print("标签字典:", self.labels_dict)

        # 2. 解析所有文件并切分window
        self.windows = []
        self.labels = []
        self.data_idx = []
        for fname in os.listdir(self.data_dir):
            if fname.startswith('MainSession_') and fname.endswith('.txt'):
                arr = self.parse_file(os.path.join(self.data_dir, fname))
                if arr.shape[0] == 0:
                    continue
                arr = arr[:, self.channel_idx]  # 只保留需要的通道
                label = self.labels_dict.get(fname, -1)
                if label == -1:
                    print(f"警告: 未找到文件 {fname} 的标签，跳过。")
                    continue
                num_windows = max(0, (arr.shape[0] - self.window_size) // self.step_size + 1)
                for i in range(num_windows):
                    start = i * self.step_size
                    end = start + self.window_size
                    if end > arr.shape[0]:
                        break
                    if i==0 or i==num_windows-1:
                        continue  # 跳过第一个和最后一个window
                    window = arr[start:end]
                    self.windows.append(window)
                    self.labels.append((label, i))
                    self.data_idx.append(fname)

        # 3. 归一化
        if len(self.windows) > 0:
            all_concat = np.concatenate(self.windows, axis=0)
            # self.mean = all_concat.mean(axis=0)
            # self.std = all_concat.std(axis=0) + 1e-8
            self.mean = np.array(global_mean)[self.channel_idx]
            self.std = np.array(global_std)[self.channel_idx] + 1e-8
            # print("每一维均值:", self.mean)
            # print("每一维方差:", self.std)
            # self.windows = [(w - self.mean) / self.std for w in self.windows]
            
            self.global_min = np.array(global_min)[self.channel_idx]
            self.global_max = np.array(global_max)[self.channel_idx]
            # print("每一维全局最小值:", self.global_min)
            # print("每一维全局最大值:", self.global_max)
        else:
            self.mean = None
            self.std = None

    def parse_file(self, filepath):
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if '[NH] Realtime data point:' in line:
                    matches = re.findall(r'(\w+)=([\-\d.]+)', line)
                    if matches:
                        values = [float(val) for key, val in matches]
                        data.append(values)
        return np.array(data)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        x = torch.tensor(self.windows[idx], dtype=torch.float32)
        
        x = torch_detrend(x)
        
        # 使用全局 mean/std 做归一化，确保 train/val 使用一致的标准化
        if self.mean is not None and self.std is not None and self.preprocess_type=="standard":
            mean_t = torch.tensor(self.mean, dtype=torch.float32)
            std_t = torch.tensor(self.std, dtype=torch.float32)
            # mean/std 形状: [features] -> 扩展到 [1, features] 以和 x ([T, features]) 广播
            x = (x - mean_t.unsqueeze(0)) / std_t.unsqueeze(0)
        elif self.preprocess_type=="minmax":
        #    print("使用全局 min/max 做归一化")
           x_min = torch.tensor(self.global_min, dtype=torch.float32)
           x_max = torch.tensor(self.global_max, dtype=torch.float32)
           x = (x - x_min.unsqueeze(0)) / (x_max.unsqueeze(0) - x_min.unsqueeze(0))
        else:
            # 作为后备：按 window 内标准化（不推荐作为长期方案）
            x_mean = x.mean(dim=0, keepdim=True)
            x_std = x.std(dim=0, keepdim=True) + 1e-8
            x = (x - x_mean) / x_std
        # x_mean = x.mean(dim=0, keepdim=True)
        # x_std = x.std(dim=0, keepdim=True) + 1e-8
        # x = (x - x_mean) / x_std
        
        y1 = torch.tensor(self.labels[idx][0], dtype=torch.long)
        y2 = torch.tensor(self.labels[idx][1], dtype=torch.long)
        return x, y1, y2, self.data_idx[idx]
    
    def shuffle_data(self):
        combined = list(zip(self.windows, self.labels, self.data_idx))
        np.random.shuffle(combined)
        self.windows[:], self.labels[:], self.data_idx[:] = zip(*combined)

# ===================== 用法示例 =====================
if __name__ == "__main__":
    # 你可以自定义参数
    window_size = 5
    step_size = 50
    channel_idx = list(range(12))  # 例如 [0,1,2] 只用前三个通道
    dataset = RingSessionDataset(DATA_DIR, LABEL_CSV, window_size=window_size, step_size=step_size, channel_idx=channel_idx)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=lambda batch: batch)

    print(f"总window数: {len(dataset)}")
    print("示例window形状:", dataset[0][0].shape, "全局标签:", dataset[0][1], "window索引:", dataset[0][2])
    print("示例window前5行:", dataset[0][0][:5])