import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import time
import argparse
from data_generation import search_files
import shutil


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

# ---------------------------
# Training Loop
# ---------------------------
def train_unet_from_npy(data_dir,out_dir,epochs=1000, batch_size=32, lr=8e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    dataset = IRDropNPYDataset(data_dir, target_size=(128, 128))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)

    model = UNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            pred = model(batch_x)
            loss = loss_fn(pred, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(loader)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.6f}")

        with open("loss_history.csv", "a") as f:
            f.write(f"{epoch+1},{avg_loss:.6f}\n")
    save_path = os.path.join(out_dir, "trained_model.pth")
    torch.save(model.state_dict(), save_path)
    print("Training complete. Model saved as trained_unet.pth")

# ---------------------------
# Entrypoint
# ---------------------------
if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Batch-process SPICE .sp files and corresponding .voltage files to train the ML model")
    parser.add_argument('-input', required=True, nargs=2, help='Path to training directory')
    parser.add_argument('-output', required=True, help='Path to input folder for prediction')
    args = parser.parse_args()

    try:
        args = parser.parse_args()
    except Exception as e:
        print(f"i believe you have not given some arguments are missing or have given them wrong({e})")
        exit(1)

        # folders = args.input.split()

    folder0, folder1 = args.input
    sp_in_0    = any(f.endswith('.sp')      for f in os.listdir(folder0))
    volt_in_1  = any(f.endswith('.voltage') for f in os.listdir(folder1))

    if not (sp_in_0 and volt_in_1):
        sp_in_1   = any(f.endswith('.sp')      for f in os.listdir(folder1))
        volt_in_0 = any(f.endswith('.voltage') for f in os.listdir(folder0))
        if sp_in_1 and volt_in_0:
            folder0, folder1 = folder1, folder0
        else:
            print("Error: Couldn't find .sp files in one folder and .voltage files in the other.")
            exit(1)
    out_dir = args.output
    generated_maps_dir = os.path.join(out_dir,"generated_maps")
    os.makedirs(generated_maps_dir, exist_ok=True)
    search_files(folder0,folder1,generated_maps_dir,False)
    # print(generated_maps_dir)
    # print("Files in generated_maps_dir:", os.listdir(out_dir))
    train_unet_from_npy(generated_maps_dir,out_dir)
    shutil.rmtree(generated_maps_dir)