import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

class LeNet5(nn.Module):
	def __init__(self):
		super(LeNet5,self).__init__()
		self.conv1=nn.Conv2d(1,6,5)
		self.pool1=nn.AvgPool2d(2,2)
		self.conv2=nn.Conv2d(6,16,5)
		self.pool2=nn.AvgPool2d(2,2)
		self.conv3=nn.Conv2d(16,120,5)
		self.fc1=nn.Linear(120,84)
		self.fc2=nn.Linear(84,10)
		
	def forward(self,x):
		x=torch.tanh(self.conv1(x))
		x=self.pool1(x)
		x=torch.tanh(self.conv2(x))
		x=self.pool2(x)
		x=torch.tanh(self.conv3(x))
		x=x.view(-1,120)
		x=torch.tanh(self.fc1(x))
		x=self.fc2(x)
		return x

transform=transforms.Compose([
	transforms.Resize((32,32)),
	transforms.ToTensor(),
	transforms.Normalize((0.5),(0.5))
])

trainset=torchvision.datasets.MNIST(root='./data',train=True,download=True,transform=transform)
testset=torchvision.datasets.MNIST(root='./data',train=False,download=True,transform=transform)
trainloader=DataLoader(trainset,batch_size=64,shuffle=True)
testloader=DataLoader(testset,batch_size=100,shuffle=False)

model=LeNet5()
criterion=nn.CrossEntropyLoss()
optimizer=optim.Adam(model.parameters(),lr=0.001)

num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    train_loss, train_correct = 0.0, 0
    for images, labels in trainloader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        train_correct += (predicted == labels).sum().item()
    
    model.eval()
    test_loss, test_correct = 0.0, 0
    with torch.no_grad():
        for images, labels in testloader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            test_correct += (predicted == labels).sum().item()
    
    print(f'Epoch [{epoch+1}/{num_epochs}]')
    print(f'  Train Loss: {train_loss/len(trainloader):.4f}, Train Acc: {100.*train_correct/len(trainset):.2f}%')
    print(f'  Test  Loss: {test_loss/len(testloader):.4f}, Test  Acc: {100.*test_correct/len(testset):.2f}%')
    
torch.save(model.state_dict(),'lenet5_minst.pth')
