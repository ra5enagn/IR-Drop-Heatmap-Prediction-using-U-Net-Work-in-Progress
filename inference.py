import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
# from tqdm import tqdm
# import pandas as pd
# import matplotlib.pyplot as plt
import time
import argparse
# from datetime import datetime
from data_generation import build_maps

# ---------------------------
# Dataset with Resize Instead of Padding
# ---------------------------
class IRDropNPYDataset(Dataset):
    def __init__(self, root_dir, target_size=(128, 128)):
        self.data = []
        self.target_size = target_size
        files = sorted(os.listdir(root_dir))
        # print("Files in generated_maps_dir:", os.listdir(root_dir))
        data_points = {f[len("current_map_") : -len(".npy")] for f in files if f.startswith("current_map_") and f.endswith(".npy")}

        for dp in data_points:
            current = np.load(os.path.join(root_dir, f"current_map_{dp}.npy"))
            pdn = np.load(os.path.join(root_dir, f"pdn_density_map_{dp}.npy"))
            distance = np.load(os.path.join(root_dir, f"voltage_source_map_{dp}.npy"))
            ir = np.load(os.path.join(root_dir, f"ir_drop_map_{dp}.npy"))

            def normalize(arr):
                arr = arr.astype(np.float32)
                return arr / np.max(arr) if np.max(arr) > 0 else arr

            current = normalize(current)
            pdn = normalize(pdn)
            distance = normalize(distance)
            ir = normalize(ir)

            x = np.stack([current, pdn, distance], axis=0)
            y = ir[None, :, :]

            self.data.append((torch.tensor(x, dtype=torch.float32),
                              torch.tensor(y, dtype=torch.float32)))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x, y = self.data[idx]
        x = F.interpolate(x.unsqueeze(0), size=self.target_size, mode='bilinear', align_corners=False).squeeze(0)
        y = F.interpolate(y.unsqueeze(0), size=self.target_size, mode='bilinear', align_corners=False).squeeze(0)
        return x, y

# ---------------------------
# U-Net Encoder-Decoder Model
# ---------------------------
class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()

        def conv_block(in_ch, out_ch, drop=0.1):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Dropout(drop),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )

        self.enc1 = conv_block(in_channels, 64, drop=0.1)
        self.enc2 = conv_block(64, 128, drop=0.2)
        self.enc3 = conv_block(128, 256, drop=0.3)
        self.enc4 = conv_block(256, 512, drop=0.4)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = conv_block(512, 1024, drop=0.5)

        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = conv_block(1024, 512, drop=0.4)
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = conv_block(512, 256, drop=0.3)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = conv_block(256, 128, drop=0.2)
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = conv_block(128, 64, drop=0.1)

        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return torch.clamp(self.final(d1), min=0.0)

def normalize(arr):
    arr = arr.astype(np.float32)
    return arr / np.max(arr) if np.max(arr) > 0 else arr

def run_prediction_model(cm, dist, updn, model_path, output_dir,base):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device,weights_only=True))
    model.eval()
    # model = torch.compile(model)

    # raw = UNet().to(device)
    # raw.load_state_dict(torch.load(model_path, map_location=device))
    # raw.eval()
    # model = torch.compile(raw)

    # current_files = sorted([f for f in os.listdir(input_folder) if f.endswith('_current_map.npy')])
    # base_names = [f[:-len('_current_map.npy')] for f in current_files]


    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # metrics_log_path = os.path.join(input_folder, f"metrics_{timestamp}.csv")
    # with open(metrics_log_path, "w") as log_file:
        # log_file.write("Sample,MAE,F1,Time\n")

    # for base in base_names:
    # start_time = time.time()

    # current_path = os.path.join(input_folder, f"{base}_current_map.npy")
    # pdn_path = os.path.join(input_folder, f"{base}_updated_pdn_density_map.npy")
    # dist_path = os.path.join(input_folder, f"{base}_voltage_distance_map.npy")
    # gt_path = os.path.join(input_folder, f"{base}_ir_drop_map.npy")

    # current = np.load(current_path)
    # pdn = np.load(pdn_path)
    # distance = np.load(dist_path)
    # ground_truth = np.load(gt_path)

    current = cm
    pdn = updn
    distance = dist

    # orig_h, orig_w = ground_truth.shape

    current = normalize(current)
    pdn = normalize(pdn)
    distance = normalize(distance)
    # ground_truth = normalize(ground_truth)

    x = np.stack([current, pdn, distance], axis=0)
    x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
    x = F.interpolate(x, size=(128, 128), mode='bilinear', align_corners=False).to(device)

    with torch.inference_mode():
        pred = model(x).cpu()
        # pred_resized = F.interpolate(pred, size=(orig_h, orig_w), mode='bicubic', align_corners=False)
        pred = pred.squeeze().numpy()
        # pred_resized = pred_resized.squeeze().numpy()

    # Skipping redundant resizing of ground truth for performance
    # ground_truth_resized = ground_truth

    # mae = np.mean(np.abs(ground_truth_resized - pred))

    # F1 Score Calculation (binary thresholding)
    # threshold = 0.1
    # y_true_bin = (ground_truth_resized > threshold).astype(np.uint8).flatten()
    # y_pred_bin = (pred > threshold).astype(np.uint8).flatten()
    # tp = np.sum((y_true_bin == 1) & (y_pred_bin == 1))
    # fp = np.sum((y_true_bin == 0) & (y_pred_bin == 1))
    # fn = np.sum((y_true_bin == 1) & (y_pred_bin == 0))
    # precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    # recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    # f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    out_csv = os.path.join(output_dir, f"ir_drop_map_{base}.csv")
    os.makedirs(output_dir, exist_ok=True)
    # out_resized_npy = os.path.join(input_folder, f"{base}_predicted_ir_drop_map_resized.npy")
    # out_png = os.path.join(input_folder, f"{base}_predicted_ir_drop_map.png")
    np.savetxt(out_csv, pred,delimiter = ',')
    # np.save(out_resized_npy, pred_resized)

    # plt.figure(figsize=(15, 5))
    # plt.subplot(1, 5, 1)
    # plt.title("Input Current")
    # plt.imshow(current, cmap="viridis")

    # plt.subplot(1, 5, 2)
    # plt.title("Input PDN")
    # plt.imshow(pdn, cmap="viridis")

    # plt.subplot(1, 5, 3)
    # plt.title("Effective Distance")
    # plt.imshow(distance, cmap="viridis")

    # plt.subplot(1, 5, 4)
    # plt.title("Ground Truth")
    # plt.imshow(ground_truth, cmap="viridis")

    # plt.subplot(1, 5, 5)
    # plt.title(f"Prediction\n(MAE: {mae:.4f}, F1: {f1:.4f})")
    # plt.imshow(pred_resized, cmap="viridis")

    # plt.tight_layout()
    # plt.savefig(out_png)
    # plt.close()

    # print(f"Saved: {out_npy}, {out_resized_npy}, MAE: {mae:.4f}, F1: {f1:.4f}, Time: {elapsed_time:.2f}s")

    # with open(metrics_log_path, "a") as log_file:
        # log_file.write(f"{base},{mae:.4f},{f1:.4f},{elapsed_time:.2f}\n")
    # elapsed_time = time.time() - start_time


if __name__ == "__main__":

	parser = argparse.ArgumentParser(description="pretect the Ir drop using a model")
	parser.add_argument('-spice_file', required=True, help='Path to spice file')
	parser.add_argument('-ml_model', required =True, help='path to the ML .pth file')
	parser.add_argument('-output', required=True, help='Path to generated IR drop map')
	args = parser.parse_args()
	try:
		args = parser.parse_args()
	except Exception as e:
		print(f"i believe you have not given some arguments are missing or have given them wrong({e})")
		exit(1)
	spice_folder = args.spice_file
	# print(spice_folder)
	# print(type(spice_folder))
	base = spice_folder.split("\\")[-1].split('.sp')[0]
	# print (base)
	# exit(0)
	start_time = time.time()
	nodes, cm, pdn, dist, updn = build_maps(spice_folder)
	run_prediction_model(cm, dist, updn,args.ml_model,args.output,base)
	print(f"prediction completed in {(time.time() - start_time)} seconds")



