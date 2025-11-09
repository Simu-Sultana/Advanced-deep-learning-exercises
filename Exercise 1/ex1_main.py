import argparse
import torch
from torch import nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from torch import optim

from my_models import ViT, CrossViT   # rename the skeleton file for your implementation / comment before testing for ResNet

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.models._utils")


def parse_args():
    parser = argparse.ArgumentParser(description='Train a neural network to classify CIFAR10')
    parser.add_argument('--model', type=str, default='r18', help='model to train (default: r18)')
    parser.add_argument('--batch-size', type=int, default=64, help='input batch size for training (default: 64)')
    parser.add_argument('--epochs', type=int, default=5, help='number of epochs to train (default: 5)')
    parser.add_argument('--lr', type=float, default=0.003, help='learning rate (default: 0.003)')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--no-cuda', action='store_true', default=False, help='disables CUDA training')
    parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('--log-interval', type=int, default=10, help='how many batches to wait before logging training status')
    parser.add_argument('--save-model', action='store_true', default=False, help='For Saving the current Model')
    parser.add_argument('--dry-run', action='store_true', default=False, help='quickly check a single pass')
    # added optimizer for improving model
    parser.add_argument('--optimizer', type=str, default='SGD', help='optimizer to use: SGD or Adam')
    parser.add_argument('--weight-decay', type=float, default=0.0, help='weight decay for optimizer')
    parser.add_argument('--scheduler', type=str, default='none', help='learning rate scheduler: none, step, cosine')

    parser.add_argument('--test', action='store_true', default=False, help='run in test mode')
    return parser.parse_args()

def train(model, trainloader, optimizer, criterion, device, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(trainloader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)/len(output)
        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(trainloader.dataset),
                       100. * batch_idx / len(trainloader), loss.item()))
            if args.dry_run:
                break

def test(model, device, test_loader, criterion, set="Test"):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)

    print('{} set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)'.format(
        set, test_loss, correct, len(test_loader.dataset),
        accuracy))
    return accuracy


def run(args):
    # Download and load the training data
    # transform = transforms.Compose([transforms.ToTensor(),
    #                                 # ImageNet mean/std values should also fit okayish for CIFAR
	# 								transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225) )
    #                                 ])

    # Add data augmentation for training ---
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1), # This means pixel values are multiplied by a random factor in the range [1 − 0.3, 1 + 0.3] = [0.7, 1.3].
        transforms.RandomRotation(15), #added these to add variation in data and help later in ViT, This randomly rotates the image by an angle sampled uniformly from −15° to +15°.
        transforms.ToTensor(),
        # transforms.Normalize(mean = (0.4914, 0.4822, 0.4465), std = (0.2023, 0.1994, 0.2010)),
        # CIFAR-10 standard normalization values
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

    # Validation & Test transforms (no augmentation) ---
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        # transforms.Normalize(mean = (0.4914, 0.4822, 0.4465), std = (0.2023, 0.1994, 0.2010)),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

    # TODO: adjust folder
    # dataset = datasets.CIFAR10(data_path, download=True, train=True, transform=train_transform)
    # trainset, valset = torch.utils.data.random_split(dataset, [int(len(dataset)*0.9), len(dataset)-int(len(dataset)*0.9)])
    # trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
    # valloader = DataLoader(valset, batch_size=64, shuffle=False)

    # Full training dataset (with augmentation)
    full_dataset = datasets.CIFAR10('./data/train', download=True, train=True)

    # Split indices
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_indices, val_indices = torch.utils.data.random_split(range(len(full_dataset)), [train_size, val_size])

    # Create subsets with different transforms
    trainset = Subset(datasets.CIFAR10('./data/train', train=True, transform=train_transform), train_indices.indices)
    valset   = Subset(datasets.CIFAR10('./data/train', train=True, transform=test_transform), val_indices.indices)

    # DataLoaders
    trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
    valloader   = DataLoader(valset, batch_size=args.batch_size, shuffle=False)


    # Download and load the test data
    # TODO: adjust folder
    testset = datasets.CIFAR10('./data/test', download=True, train=False, transform=test_transform)
    testloader = DataLoader(testset, batch_size=args.batch_size, shuffle=False) # convert shuffle to False for consistent results

    # Build a feed-forward network
    print(f"Using {args.model}")
    if args.model == "r18":
        model = models.resnet18(pretrained=False) # model = models.resnet18(weights=None)
    elif args.model == "vit":
        model = ViT(image_size = 32, patch_size = 8, num_classes = 10, dim = 64,
                    depth = 2, heads = 8, mlp_dim = 128, dropout = 0.1,
                    emb_dropout = 0.1) 
    elif args.model == "cvit":
        model = CrossViT(image_size = 32, num_classes = 10, sm_dim = 64, 
                         lg_dim = 128, sm_patch_size = 8, sm_enc_depth = 2,
                         sm_enc_heads = 8, sm_enc_mlp_dim = 128, 
                         sm_enc_dim_head = 64, lg_patch_size = 16, 
                         lg_enc_depth = 2, lg_enc_heads = 8, 
                         lg_enc_mlp_dim = 128, lg_enc_dim_head = 64,
                         cross_attn_depth = 2, cross_attn_heads = 8,
                         cross_attn_dim_head = 64, depth = 3, dropout = 0.1,
                         emb_dropout = 0.1)

    # Define the loss
    criterion = nn.CrossEntropyLoss(reduction="sum")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model.to(device)
    # optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)

    if args.optimizer.lower() == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay) # weight_decay adds L2 regularization to the loss function to prevent overfitting, Weight decay adds a penalty to large model weights
    elif args.optimizer.lower() == "adam":
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer.lower() == "adamw": # AdamW decouples weight decay from the gradient update, leading to better generalization performance.
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = None # Schedulers adjust the LR dynamically during training to improve convergence.
    if args.scheduler.lower() == "cosine": # Gradually reduces the learning rate following a cosine curve.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.scheduler.lower() == "step": # Decreases the LR by a constant factor gamma (γ) every step_size epochs.
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1) # step_size → Number of epochs before LR decay, gamma → Multiplicative factor (e.g., 0.1 means LR drops by 10×).
    
    best_val_acc = 0.0

    if args.test:
        print(">>>" + "-"*50)
        print("Running in test mode...")
        model.load_state_dict(torch.load(f"best_model_{args.model}_{args.epochs}.pth"))
        test(model, device, testloader, criterion)
        print("-"*50 + "<<<")
        return

    else:
        print(">>>" + "-"*50)
        print("Running in training mode...")
        print(f'Parameters: {args}')
        print(f"Training samples: {len(trainset)}, Validation samples: {len(valset)}")
        for epoch in range(1, args.epochs + 1):
            train(model, trainloader, optimizer, criterion, device, epoch)
            val_acc = test(model, device, valloader, criterion, set="Validation")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), f"best_model_{args.model}_{args.epochs}.pth")
                print(f"Saved new best model with val acc: {val_acc:.2f}%")

            if scheduler is not None:
                scheduler.step()

        print(f"\nTraining complete. Best Validation Accuracy: {best_val_acc:.2f}%")

        #Load the best model before testing
        model.load_state_dict(torch.load(f"best_model_{args.model}_{args.epochs}.pth"))
        test(model, device, testloader, criterion)
        print("-"*50 + "<<<")

if __name__ == '__main__':
    args = parse_args()
    run(args)
