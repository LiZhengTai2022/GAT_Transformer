# Import necessary packages
import torch
import time
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from model.GCN_model import ModifiedModel
import numpy as np
from torch_geometric.data import Batch
from torch.cuda.amp import GradScaler, autocast  # For mixed precision training


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

# Load data
X_train_comp = torch.load('X_train_comp.pt')
X_test_comp = torch.load('X_test_comp.pt')
X_valid_comp = torch.load('X_valid_comp.pt')
X_train_seq = torch.load('X_train_seq.pt')
X_test_seq = torch.load('X_test_seq.pt')
X_valid_seq = torch.load('X_valid_seq.pt')

y_train = torch.load('y_train.pt')
y_test = torch.load('y_test.pt')
y_valid = torch.load('y_valid.pt')

num_protein_features = torch.load('num_protein_features.pt')

# Create a custom dataset
class MyDataset(Dataset):
    def __init__(self, data_comp, data_seq, labels, device):
        # 直接将数据和标签移至设备，假设它们是torch_geometric的Data对象或已经是张量
        self.data_comp = data_comp.to(device) if hasattr(data_comp, 'to') else data_comp
        self.data_seq = data_seq.to(device) if hasattr(data_seq, 'to') else data_seq
        self.labels = labels.to(device) if hasattr(labels, 'to') else torch.tensor(labels).to(device)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data_comp[idx], self.data_seq[idx], self.labels[idx]

# Set hyperparameters
TRAIN_BATCH_SIZE = 256  # Reduced batch size
TEST_BATCH_SIZE = 256   # Reduced batch size
LR = 0.0001
NUM_EPOCHS = 2000
PATIENCE = 500 
DELTA = 0.00001  

# Instantiate model
num_node_features = 3
model_dim = 256
num_heads = 64
num_layers = 64
dropout = 0.5
output_dim = 1
model = ModifiedModel(num_node_features, num_protein_features, model_dim, num_heads, dropout, output_dim).to(device)


# Prepare dataloaders
def my_collate(batch):
    data_comp, data_seq, labels = zip(*batch)
    data_comp = Batch.from_data_list(data_comp)  # 处理图结构数据
    data_seq = pad_sequence(data_seq, batch_first=True)  # 对序列数据进行填充
    # 直接将labels转换成Tensor，避免使用NumPy
    labels = torch.tensor(labels, dtype=torch.float32)  # 假设labels已经是在CPU上的数值列表
    
    return data_comp, data_seq, labels


# 创建训练数据加载器
train_loader = DataLoader(MyDataset(X_train_comp, X_train_seq, y_train, device), batch_size=TRAIN_BATCH_SIZE, shuffle=True, collate_fn=my_collate)

# 创建测试数据加载器
test_loader = DataLoader(MyDataset(X_test_comp, X_test_seq, y_test, device), batch_size=TEST_BATCH_SIZE, shuffle=False, collate_fn=my_collate)

# 创建验证数据加载器
valid_loader = DataLoader(MyDataset(X_valid_comp, X_valid_seq, y_valid, device), batch_size=TEST_BATCH_SIZE, shuffle=False, collate_fn=my_collate)


# Define loss function, optimizer, and learning rate scheduler
criterion = torch.nn.MSELoss(reduction='mean')
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
# 替换学习率调度器为OneCycleLR
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.01, epochs=NUM_EPOCHS, steps_per_epoch=len(train_loader))

for epoch in range(NUM_EPOCHS):
    # Training loop开始
    for batch_idx, (data_comp, data_seq, target) in enumerate(train_loader):
        # 前向传播、损失计算、反向传播等代码
        optimizer.step()
        # 更新学习率
        scheduler.step()  # 注意：这是在batch循环中

# Initialize best MSE and patience counter
best_mse = float('inf')
patience_counter = 0

# Train model
for epoch in range(NUM_EPOCHS):
    start_time = time.time()
    model.train()
    running_loss = 0.0
    
    for batch_idx, (data_comp, data_seq, target) in enumerate(train_loader):
        data_comp = data_comp.to(device)
        data_seq = data_seq.to(device)
        target = target.to(device).float().view(-1, 1)  # Ensure shape alignment
        optimizer.zero_grad()

        # Use autocast for mixed precision
        output = model(data_comp, data_seq)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # Calculate average training loss for the epoch
    avg_train_loss = running_loss / len(train_loader)

    # Evaluate model on validation data
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for data_comp, data_seq, target in valid_loader:
            data_comp = data_comp.to(device)
            data_seq = data_seq.to(device)
            target = target.to(device).float().view(-1, 1)  # Ensure shape alignment

            output = model(data_comp, data_seq)
            val_loss += criterion(output, target).item()

            all_preds.extend(output.cpu().squeeze().numpy())
            all_targets.extend(target.cpu().squeeze().numpy())

    # Calculate average validation loss
    avg_val_loss = val_loss / len(valid_loader)

    # Calculate evaluation metrics
    test_mse = mean_squared_error(all_targets, all_preds)
    test_mae = mean_absolute_error(all_targets, all_preds)
    test_r2 = r2_score(all_targets, all_preds)

    # Update the learning rate based on validation loss
    scheduler.step(avg_val_loss)

    # Update best MSE and save best model
    if test_mse < best_mse:
        best_mse = test_mse
        torch.save(model.state_dict(), 'best_model.pth')
        print("🔥New best MSE found: %.6f. Saving model." % best_mse)
        patience_counter = 0
    else:
        patience_counter += 1

    # Save model every 50 epochs
    if (epoch + 1) % 50 == 0:
        torch.save(model.state_dict(), 'model_epoch_%d.pth' % (epoch + 1))
        print("Model saved at epoch: %d" % (epoch + 1))

    print('\nEpoch: %d/%d - Train Loss: %.6f, Val Loss: %.6f, MSE: %.6f, MAE: %.6f, R2 Score: %.6f, best MSE: %.6f' %
          (epoch + 1, NUM_EPOCHS, avg_train_loss, avg_val_loss, test_mse, test_mae, test_r2, best_mse))
    print("Elapsed Time: %.6f seconds\n" % (time.time() - start_time))

    # Check early stopping condition
    if patience_counter >= PATIENCE:
        print("⛔Early stopping triggered.")
        break
