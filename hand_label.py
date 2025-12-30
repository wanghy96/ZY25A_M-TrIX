import os
import re
import difflib
import pandas as pd
import numpy as np
import tkinter as tk
import tkinter.font as tkfont
from tkinter import messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

DATA_DIR = 'data_all_us'
LABEL_CSV = 'labels_all.csv'
METADATA_CSV = 'all_11_15.csv'


#read andplot csv
csv_read = pd.read_csv(METADATA_CSV, encoding='GB2312')
print(csv_read.head())

def parse_file(filepath):
    data = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if '[NH] Realtime data point:' in line:
                    matches = re.findall(r'(\w+)=([\-\d.]+)', line)
                    if matches:
                        values = [float(val) for key, val in matches]
                        data.append(values)
    except Exception:
        return np.empty((0, 0))
    if len(data) == 0:
        return np.empty((0, 0))
    return np.array(data)


def best_metadata_match(fname, meta_df):
    # clean candidate names
    print("columns:", meta_df.columns)
    if '文件名' not in meta_df.columns:
        return None, 0.0
    candidates = meta_df['文件名'].fillna('').astype(str).str.strip().tolist()
    # compute best ratio
    best_idx = -1
    best_ratio = 0.0
    for i, cand in enumerate(candidates):
        if not cand:
            continue
        ratio = difflib.SequenceMatcher(None, fname, cand).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = i
    if best_idx == -1:
        return None, 0.0
    return meta_df.iloc[best_idx].to_dict(), best_ratio


class LabelingApp:
    def __init__(self, master, data_dir, unlabeled_files, labels_df, meta_df):
        self.master = master
        self.master.title('手动标注工具')
        # 更大的默认窗口和最小尺寸，便于阅读
        try:
            self.master.geometry('1800x1200')
            self.master.minsize(1200, 800)
        except Exception:
            pass
        self.data_dir = data_dir
        self.unlabeled = unlabeled_files
        self.labels_df = labels_df
        self.meta_df = meta_df
        self.index = 0

        # GUI layout
        # 使用更大字体以便在大窗口中清晰显示
        font = tkfont.Font(size=24)
        self.info_text = tk.Text(master, height=15, width=100, font=font)
        self.info_text.pack(fill=tk.X, padx=8, pady=6)

        # 更大的 matplotlib 图尺寸，并让画布随窗口伸缩
        self.fig, self.ax = plt.subplots(figsize=(20, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=master)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        entry_frame = tk.Frame(master)
        entry_frame.pack(fill=tk.X, padx=8, pady=6)
        tk.Label(entry_frame, text='标签:', font=font).pack(side=tk.LEFT)
        self.entry = tk.Entry(entry_frame)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

        btn_frame = tk.Frame(master)
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text='保存并下一个', command=self.save_and_next, font=font).pack(side=tk.LEFT)
        tk.Button(btn_frame, text='跳过', command=self.skip, font=font).pack(side=tk.LEFT)
        tk.Button(btn_frame, text='退出', command=self.quit, font=font).pack(side=tk.LEFT)

        self.show_current()

    def show_current(self):
        if self.index >= len(self.unlabeled):
            messagebox.showinfo('完成', '全部文件已标注完毕！')
            self.master.destroy()
            return
        fname = self.unlabeled[self.index]
        filepath = os.path.join(self.data_dir, fname)
        sample = parse_file(filepath)
        # try to extract IMU axes columns if available
        if sample.size == 0:
            sample_plot = None
        else:
            # keep original behavior: use columns 3:6 if available
            if sample.shape[1] >= 6:
                sample_plot = sample[:, 3:6]
            else:
                sample_plot = sample

        # find best metadata match
        meta_row, score = best_metadata_match(fname, self.meta_df)
        
        print("Filename:", fname)
        print("Best Match Metadata Row:", meta_row)
        print("Match Score:", score)
        
        # meta row as a substring in fname, is like
        if meta_row is not None and meta_row['文件名'] in fname:
            score = 1.0

        # update info_text
        self.info_text.delete('1.0', tk.END)
        self.info_text.insert(tk.END, f'文件: {fname}\n')
        if meta_row is not None and score == 1:
            self.info_text.insert(tk.END, f'匹配度: {score:.2f}\n')
            for k, v in meta_row.items():
                self.info_text.insert(tk.END, f'{k}: {v}\n')
        else:
            self.info_text.insert(tk.END, '未找到相似的 metadata 行\n')

        # update plot
        self.ax.clear()
        if sample_plot is None or sample_plot.size == 0:
            self.ax.text(0.5, 0.5, '无数据可显示', ha='center', va='center')
        else:
            t = np.arange(sample_plot.shape[0])
            if sample_plot.shape[1] >= 1:
                self.ax.plot(t, sample_plot[:, 0], label='IMU X')
            if sample_plot.shape[1] >= 2:
                self.ax.plot(t, sample_plot[:, 1], label='IMU Y')
            if sample_plot.shape[1] >= 3:
                self.ax.plot(t, sample_plot[:, 2], label='IMU Z')
            self.ax.set_title(fname)
            self.ax.legend(loc='upper right')
        self.canvas.draw()

        # clear entry
        self.entry.delete(0, tk.END)

    def save_and_next(self):
        label = self.entry.get().strip()
        if label == '':
            if not messagebox.askyesno('确认', '标签为空，仍然保存吗？'):
                return
        fname = self.unlabeled[self.index]
        new_row = pd.DataFrame([{'filename': fname, 'label': label}])
        self.labels_df = pd.concat([self.labels_df, new_row], ignore_index=True)
        try:
            self.labels_df.to_csv(LABEL_CSV, index=False)
        except Exception as e:
            messagebox.showerror('错误', f'保存失败: {e}')
            return
        self.index += 1
        self.show_current()

    def skip(self):
        self.index += 1
        self.show_current()

    def quit(self):
        if messagebox.askyesno('退出', '确定退出？未保存的内容会保留至当前已保存的文件。'):
            self.master.destroy()


def main():
    # load metadata
    try:
        meta_df = pd.read_csv(METADATA_CSV, dtype=str, encoding='GB2312')
        # strip whitespace in 文件名
        if '文件名' in meta_df.columns:
            meta_df['文件名'] = meta_df['文件名'].fillna('').astype(str).str.strip()
    except Exception:
        meta_df = pd.DataFrame()

    # prepare labels file
    if os.path.exists(LABEL_CSV):
        labels_df = pd.read_csv(LABEL_CSV, dtype=str)
        labeled_files = set(labels_df['filename'].astype(str).tolist())
    else:
        labels_df = pd.DataFrame(columns=['filename', 'label'])
        labeled_files = set()

    # find data files
    if not os.path.isdir(DATA_DIR):
        messagebox.showerror('错误', f"数据目录不存在: {DATA_DIR}")
        return
    all_files = [f for f in os.listdir(DATA_DIR) if f.startswith('MainSession_') and f.endswith('.txt')]
    unlabeled = [f for f in all_files if f not in labeled_files]

    if len(unlabeled) == 0:
        print('没有未标注文件。')
        return

    root = tk.Tk()
    app = LabelingApp(root, DATA_DIR, unlabeled, labels_df, meta_df)
    root.mainloop()


if __name__ == '__main__':
    main()