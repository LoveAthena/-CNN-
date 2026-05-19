import torch
# 神经网络模块，包含所有层定义（Conv2d, Linear, AvgPool2d 等）
import torch.nn as nn
# 优化器模块，包含 Adam, SGD 等参数更新算法
import torch.optim as optim
# 计算机视觉工具库，提供常用数据集（MNIST, CIFAR10）和图像处理
import torchvision
# 图像预处理工具，用于组合多种数据变换操作
import torchvision.transforms as transforms
# 数据加载器，用于批量读取数据并支持多线程
from torch.utils.data import DataLoader

class LeNet5(nn.Module):
	def __init__(self):
        # 调用父类（nn.Module）的构造函数，必须写
		super(LeNet5,self).__init__()
        # ----- 第一个卷积层 -----
        # 参数：输入通道数=1（灰度图），输出通道数=6（6个卷积核），卷积核大小=5x5
		self.conv1=nn.Conv2d(1,6,5)
        # 平均池化层：窗口大小2x2，步幅=2（图像尺寸减半）
		self.pool1=nn.AvgPool2d(2,2)
        # ----- 第二个卷积层 -----
        # 输入通道=6（上一层的输出），输出通道=16，卷积核=5x5
		self.conv2=nn.Conv2d(6,16,5)
		self.pool2=nn.AvgPool2d(2,2)
        # ----- 第三个卷积层 -----
        # 输入通道=16，输出通道=120（原 LeNet-5 设计），卷积核=5x5
		self.conv3=nn.Conv2d(16,120,5)
        # ----- 全连接层 -----
        # 第一层全连接：输入120个特征（来自conv3展平），输出84个神经元
		self.fc1=nn.Linear(120,84)
        # 输出层：84个输入，10个输出（对应MNIST的10个数字类别）
		self.fc2=nn.Linear(84,10)
            
	# 前向传播函数：定义数据如何通过网络	
	def forward(self,x):
        # 输入 x: [batch_size, 1, 32, 32]
        
        # 卷积1 + tanh激活：输出 [batch, 6, 28, 28]（32-5+1=28）
		x=torch.tanh(self.conv1(x))
		x=self.pool1(x)
        # 卷积2 + tanh激活：输出 [batch, 16, 10, 10]（14-5+1=10）
		x=torch.tanh(self.conv2(x))
		x=self.pool2(x)
        # 卷积3 + tanh激活：输出 [batch, 120, 1, 1]（5-5+1=1）
		x=torch.tanh(self.conv3(x))
        # 展平操作：将 [batch, 120, 1, 1] 变成 [batch, 120]
        # -1 表示自动计算 batch 大小
		x=x.view(-1,120)
        # 全连接1 + tanh激活：输出 [batch, 84]
		x=torch.tanh(self.fc1(x))
        # 输出层：得到10个类别的分数（logits），不激活（留给CrossEntropyLoss做softmax）
		x=self.fc2(x)
		return x  # 返回 [batch, 10] 的分数

# 定义数据预处理流程（使用 Compose 组合多个操作）
transform=transforms.Compose([
    # 1. 调整图像大小：LeNet-5 原始设计需要 32x32 输入
    #    MNIST 原本是 28x28，需要放大
	transforms.Resize((32,32)),
    # 2. 转换为张量：将 PIL 图像或 numpy 数组转为 PyTorch 张量
    #    同时将像素值从 [0, 255] 缩放到 [0, 1]
	transforms.ToTensor(),
    # 3. 归一化：将 [0,1] 范围变成 [-1, 1]
    #    公式：output = (input - mean) / std
    #    这里 mean=0.5, std=0.5，所以 output = (input - 0.5) / 0.5 = 2*input - 1
    #    注意：MNIST 是单通道，所以元组里只有一个数，后面要加逗号
	transforms.Normalize((0.5),(0.5))
])
# 加载训练集
# root: 数据保存路径
# train=True: 加载训练集（60000张图片）
# download=True: 如果本地没有就自动下载
# transform: 应用上面定义的预处理
trainset=torchvision.datasets.MNIST(root='./data',train=True,download=True,transform=transform)
testset=torchvision.datasets.MNIST(root='./data',train=False,download=True,transform=transform)

# 创建数据加载器
# batch_size=64: 每次取64张图片一起处理
# shuffle=True: 每个 epoch 随机打乱顺序，防止模型记住顺序

trainloader=DataLoader(trainset,batch_size=64,shuffle=True)
testloader=DataLoader(testset,batch_size=100,shuffle=False)

# 创建 LeNet-5 模型实例
model=LeNet5()

# 定义损失函数：交叉熵损失（Cross Entropy Loss）
# 用于多分类问题，内部自动做 softmax + 计算负对数似然
criterion=nn.CrossEntropyLoss()

# 定义优化器：Adam（Adaptive Moment Estimation）
# model.parameters(): 告诉优化器要更新哪些参数（所有权重和偏置）
# lr=0.001: 学习率，控制参数更新的步长
optimizer=optim.Adam(model.parameters(),lr=0.001)

num_epochs = 10
for epoch in range(num_epochs):
    # ========== 训练阶段 ==========
    # 设置为训练模式（影响 Dropout、BatchNorm 等层的行为）
    model.train()
    train_loss, train_correct = 0.0, 0
    # 遍历训练集的所有 batch
    for images, labels in trainloader:
        # 1. 清空梯度（重要！PyTorch 默认累加梯度）
        optimizer.zero_grad()
        # 2. 前向传播：将图片输入模型，得到预测结果
        outputs = model(images)
        # 3. 计算损失：比较预测值和真实标签
        loss = criterion(outputs, labels)
        # 4. 反向传播：计算每个参数的梯度
        loss.backward()
        # 5. 更新参数：根据梯度优化模型参数
        optimizer.step()
        # ----- 统计信息（不参与梯度计算）-----
        # 累加损失（loss.item() 将张量转为 Python 数字）
        train_loss += loss.item()

        # 找出预测分数最高的类别（沿着第1维，即类别维）
        # outputs.data: 获取张量值（不包含梯度信息）
        # dim=1: 在第1维（10个类别）上找最大值

        _, predicted = torch.max(outputs.data, 1)

        # 计算正确预测的数量
        # predicted == labels: 布尔张量，True=正确
        # .sum(): 求和（True=1, False=0）
        train_correct += (predicted == labels).sum().item()
    
    # ========== 测试阶段 ==========
    # 设置为评估模式

    model.eval()
    test_loss, test_correct = 0.0, 0

     # 禁用梯度计算（节省内存和计算时间）
    with torch.no_grad():
        for images, labels in testloader:
            # 前向传播（不需要计算梯度）

            outputs = model(images)
            
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            test_correct += (predicted == labels).sum().item()
    
    print(f'Epoch [{epoch+1}/{num_epochs}]')
    # 训练集平均损失和准确率
    # len(trainloader): batch 数量 = 60000 / 64 ≈ 938
    # len(trainset): 训练集总样本数 = 60000
    print(f'  Train Loss: {train_loss/len(trainloader):.4f}, Train Acc: {100.*train_correct/len(trainset):.2f}%')
    print(f'  Test  Loss: {test_loss/len(testloader):.4f}, Test  Acc: {100.*test_correct/len(testset):.2f}%')
    
torch.save(model.state_dict(),'lenet5_minst.pth')
