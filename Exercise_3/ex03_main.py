## Standard libraries
import os
import numpy as np
import tqdm
import pandas as pd
import argparse
from typing import Union, Dict

## Imports for plotting
import matplotlib.pyplot as plt
import seaborn as sns

## Imports for data loading
from pathlib import Path

## PyTorch & DL
import torch
import torch.utils.data as data
import torch.optim as optim
import torchmetrics
import torchvision

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from collections import deque

# Deterministic operations on GPU
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

## Misc
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc

from ex03_data import get_datasets, TransformTensorDataset
from ex03_model import ShallowCNN
from ex03_ood import score_fn
import random


def parse_args():
    parser = argparse.ArgumentParser(description='Configure training/inference/sampling for EBMs')
    parser.add_argument('--data_dir', type=str, default="./data",
                        help='path to directory with glyph image data')
    parser.add_argument('--ckpt_dir', type=str, default="./saved_models",
                        help='path to directory where model checkpoints are stored')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='input batch size for training (default: 32)')
    parser.add_argument('--num_epochs', type=int, default=120,
                        help='number of epochs to train (default: 120)')
    parser.add_argument('--cbuffer_size', type=int, default=128,
                        help='num. images per class in the sampling reservoir (default: 128)')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='learning rate (default: 1e-4)')
    parser.add_argument('--lr_gamma', type=float, default=0.97,
                        help='exponentional learning rate decay factor (default: 0.97)')
    parser.add_argument('--lr_stepsize', type=int, default=2,
                        help='learning rate decay step size (default: 2)')
    parser.add_argument('--alpha', type=int, default=0.1,
                        help='strength of L2 regularization (default: 0.1)')
    parser.add_argument('--num_classes', type=int, default=42,
                        help='number of output nodes/classes (default: 1 (EBM), 42 (JEM))')
    parser.add_argument('--ccond_sample', type=bool, default=False,
                        help='flag that specifies class-conditional or unconditional sampling (default: false')
    parser.add_argument('--num_workers', type=int, default="5",
                        help='number of loading workers, needs to be 0 for Windows')
    return parser.parse_args()


class MCMCSampler:
    def __init__(self, model, img_shape, sample_size, num_classes, cbuffer_size=256):
        """
        MCMC sampler that uses SGLD.

        :param model: Neural network to use for modeling the energy function E_\theta, energy-based model for gradient calculation
        :param img_shape: Image shape (height x width), to determine the shape of the synthesized images
        :param sample_size: Number of images to sampled during synthesis, 
        :param num_classes: Number of output nodes, i.e., number of classes
        :param cbuffer_size: Size of the buffer per class the is being retained for reservoir sampling, maximum number of stored samples per class
        """
        super().__init__()
        self.model = model
        self.img_shape = img_shape
        self.sample_size = sample_size
        self.num_classes = num_classes
        self.cbuffer_size = cbuffer_size # number of samples generated per class to be stored in the buffer
        # --- replay buffers ---
        self.class_buffers = [
            deque(maxlen=cbuffer_size) for _ in range(num_classes)
        ]
        self.uncond_buffer = deque(maxlen=cbuffer_size)

    def synthesize_samples(self, clabel=None, steps=60, step_size=10, return_img_per_step=False):
        """
        Synthesize images from the current parameterized q_\theta

        :param model: Neural network to use to model E_theta
        :param clabel: Class label(s) used to sample the buffer
        :param steps: Number of iterations in the MCMC algorithm, how many times you update the sample or how long you run the chain
        :param step_size: Learning rate/update step size
        :param return_img_per_step: images during MCMC-based synthesis, whether to save intermediate samples
        :return: synthesized images
        """
        # Before MCMC: set model parameters to "required_grad=False"
        # because we are only interested in the gradients of the input.
        is_training = self.model.training # store current training state
        self.model.eval() # set to eval mode
        for p in self.model.parameters(): # disable gradients for model parameters, we only need gradients w.r.t. input
            p.requires_grad = False

        # Enable gradient calculation if not already the case
        #had_gradients_enabled = torch.is_grad_enabled()
        #torch.set_grad_enabled(True)

        # TODO (3.3): Implement SGLD-based synthesis with reservoir sampling

        # Sample initial data points x^0 to get a starting point for the sampling process.
        # As seen in the lecture and the theoretical recap, there exist multiple variants how we can approach this task.

        # --> Here, you should use non-persistent short-run MCMC and combine it with reservoir sampling. This means that
        # you sample a small portion of new images from random Gaussian noise, while the rest is taking from a buffer
        # that is re-populated at the end of synthesis.

        # In practical terms, you want to create a buffer that persists across epochs
        # (consider saving that into a field of this class). In this buffer, you store the synthesized samples after
        # each SGLD procedure. In the class-conditional setting, you want to have individual buffers per class.
        # Please make sure that you keep the buffer finite to not run into memory-related problems.

        device = next(self.model.parameters()).device
        batch_size = self.sample_size
        conditional = clabel is not None

        imgs = []

        # --- select replay buffer ---
        if conditional:
            clabel = clabel.to(device)

            # per-sample buffer selection
            for y in clabel.tolist():
                buf = self.class_buffers[y]

                if len(buf) > 0 and random.random() > 0.05:
                    img = random.choice(buf)
                else:
                    img = torch.rand(1, *self.img_shape) * 2 - 1

                imgs.append(img)
        else:
            for _ in range(batch_size):
                if len(self.uncond_buffer) > 0 and random.random() > 0.05:
                    img = random.choice(self.uncond_buffer)
                else:
                    img = torch.rand(1, *self.img_shape) * 2 - 1

                imgs.append(img)

        # # --- initialize x^0 (95% buffer, 5% noise) ---
        # n_random = max(1, int(0.05 * batch_size)) # start from random noise for 5% of the batch
        # n_buffer = batch_size - n_random # start from buffer samples for the rest of the batch

        # imgs = []

        # if len(buffer) > 0 and n_buffer > 0: # only sample from buffer if it contains samples
        #     n_buffer = min(n_buffer, len(buffer)) # adjust n_buffer if not enough samples in buffer
        #     buffer_samples = torch.stack(
        #         random.sample(list(buffer), n_buffer) # randomly sample n_buffer samples from the class-specific buffer
        #     )
        #     imgs.append(buffer_samples) # add buffer samples to the initial images

        # n_missing = batch_size - sum(x.shape[0] for x in imgs) # number of samples still needed to reach batch size
        # random_samples = torch.rand((n_missing, *self.img_shape)) * 2 - 1 # random samples in [-1, 1], generate random noise samples
        # imgs.append(random_samples) # add random noise samples to the initial images

        inp_imgs = torch.cat(imgs, dim=0).to(device) # concatenate all initial samples to form the batch (B, C, H, W)
        #inp_imgs = inp_imgs.detach() # current image depends only on the previous and not the ones before
        #inp_imgs.requires_grad = True

        # List for storing generations at each step
        imgs_per_step = []

        noise = torch.randn(inp_imgs.shape, device=inp_imgs.device)

        with torch.enable_grad():
            inp_imgs = inp_imgs.detach() # current image depends only on the previous and not the ones before
            inp_imgs.requires_grad = True

            # Execute K MCMC steps
            for _ in range(steps): # refine the images over K steps
                # (1) Add small noise to the input 'inp_imgs' (which are normalized to a range of -1 to 1).
                # This corresponds to the Brownian noise that allows to explore the entire parameter space.
                noise.normal_(0, 0.005) # re-sample noise at each step
                inp_imgs.data.add_(noise.data) # add noise to the images
                inp_imgs.data.clamp_(min=-1.0, max=1.0)
                # (2) Calculate gradient-based score function at the current step. In case of the JEM implementation AND
                # class-conditional sampling (which is optional from a methodological point of view), make sure that you
                # plug in some label information as well as we want to calculate E(x,y) and not only E(x).
                energy = -self.model(inp_imgs, clabel)
                energy.sum().backward()
                inp_imgs.grad.data.clamp_(-0.03, 0.03) # For stabilizing and preventing too high gradients
                # (3) Perform gradient ascent to regions of higher probability
                # (gradient descent if we consider the energy surface!). You can use the parameter 'step_size' which can be
                # considered the learning rate of the SGLD update.
                inp_imgs.data.add_(- step_size * inp_imgs.grad.data) # gradient descent on energy surface, x += - lr * dE/dx
                # After the update, we need to zero the gradients before the next iteration
                inp_imgs.grad.detach_()
                inp_imgs.grad.zero_() # or inp_imgs.grad = None
                inp_imgs.data.clamp_(min=-1.0, max=1.0)
                # (4) Optional: save (detached) intermediate images in the imgs_per_step variable
                if return_img_per_step:
                    imgs_per_step.append(inp_imgs.clone().detach())

        for p in self.model.parameters():
            p.requires_grad = True
        self.model.train(is_training)

        #torch.set_grad_enabled(had_gradients_enabled)

        # At the end of the synthesis process, make sure to update the replay buffer with the newly synthesized images.
        # Add new images to the buffer
        MAX_BUF = self.cbuffer_size
        # --- update replay buffer ---
        with torch.no_grad():
            imgs_cpu = inp_imgs.detach().cpu()
            if conditional:
                for img, y in zip(imgs_cpu, clabel.cpu()):
                    if img.dim() == 3:
                        img = img.unsqueeze(0)
                    self.class_buffers[y.item()].append(img) # add image to the class-specific buffer
            else:
                for img in imgs_cpu:
                    if img.dim() == 3:
                        img = img.unsqueeze(0)
                    self.uncond_buffer.append(img) # add image to the unconditional buffer

        if return_img_per_step:
            return torch.stack(imgs_per_step, dim=0)
        else:
            return inp_imgs


class JEM(pl.LightningModule):
    def __init__(self, img_shape, batch_size, num_classes=42, cbuffer_size=256, ccond_sample=False, alpha=0.1, lmbd=0.1,
                 lr=1e-4, lr_stepsize=1, lr_gamma=0.97, m_in=0, m_out=-10, steps=60, step_size_decay=1.0, **MODEL_args):
        super().__init__()
        self.save_hyperparameters()

        self.img_shape = img_shape
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.ccond_sample = ccond_sample
        self.cnn = ShallowCNN(**MODEL_args)

        # During training, we want to use the MCMC-based sampler to synthesize images from the current q_\theta and
        # use these in the contrastive loss functional to update the model parameters \theta.
        # (Intuitively, we alternate between sampling from q_\theta and updating q_\theta, which is a quite challenging
        # minmax setting with an adversarial interpretation.)
        self.sampler = MCMCSampler(self.cnn, img_shape=img_shape, sample_size=batch_size, num_classes=num_classes,
                                   cbuffer_size=cbuffer_size)
        self.example_input_array = torch.zeros(1, *img_shape)  # this is used to validate data and model compatability

        # If you want, you can use Torchmetrics to evaluate your classification performance!
        # For example, if we want to populate the metrics after each training step using the predicted logits and
        # classification ground truth y:
        #         self.train_metrics.update(logits, y) --> populate the running metrics buffer
        # We can then log the metrics using on_step=False and on_epoch=True so that they only get computed at the
        # end of each epoch.
        #         self.log_dict(self.train_metrics, on_step=False, on_epoch=True)
        # Please refer to the torchmetrics documentation if this process is not clear.
        metrics = torchmetrics.MetricCollection([torchmetrics.CohenKappa(num_classes=num_classes,task='multiclass'),
                                                 torchmetrics.AveragePrecision(num_classes=num_classes,task='multiclass'),
                                                 torchmetrics.AUROC(num_classes=num_classes,task='multiclass'),
                                                 torchmetrics.MatthewsCorrCoef(num_classes=num_classes,task='multiclass'),
                                                 torchmetrics.CalibrationError(task='multiclass',num_classes=num_classes)])
        dyna_metrics = [torchmetrics.Accuracy,
                        torchmetrics.Precision,
                        torchmetrics.Recall,
                        torchmetrics.Specificity,
                        torchmetrics.F1Score]

        self.train_metrics = metrics.clone(prefix='train_')
        self.valid_metrics = metrics.clone(prefix='val_')
        for mode in ['micro', 'macro']:
            self.train_metrics.add_metrics(
                {f"{mode}_{m.__name__}": m(average=mode, num_classes=num_classes,task='multiclass') for m in dyna_metrics})
            self.valid_metrics.add_metrics(
                {f"{mode}_{m.__name__}": m(average=mode, num_classes=num_classes,task='multiclass') for m in dyna_metrics})

        self.hp_metric = torchmetrics.AveragePrecision(num_classes=num_classes,task='multiclass')

    def forward(self, x, labels=None):
        z = self.cnn(x, labels)
        return z

    def configure_optimizers(self):
        # We typically do not want to have momentum enabled. This is because when training the EBM using alternating
        # steps of synthesis and model update, we constantly shift the energy surface, making it hard to make momentum
        # helpful.
        optimizer = optim.Adam(self.parameters(), lr=self.hparams.lr, betas=(0.0, 0.999))

        # Exponential decay over epochs
        scheduler = optim.lr_scheduler.StepLR(optimizer, self.hparams.lr_stepsize,
                                              gamma=self.hparams.lr_gamma)
        return [optimizer], [scheduler]

    def px_step(self, batch, ccond_sample=False):
        # TODO (3.4): Implement p(x) step.
        # In addition to calculating the contrastive loss, also consider using an L2 regularization loss. This allows us
        # to constrain the Lipshitz constant by penalizes too large energies and makes sure that the energiers maintain
        # similar magnitudes across epochs.
        # E.g.:
        #         reg_loss = self.hparams.alpha * (real_out ** 2 + synth_out ** 2).mean()
        #         cdiv_loss = ...
        #         loss = reg_loss + cdiv_loss

        synthesized_imgs = []

        real_imgs, labels = batch
        if not ccond_sample:
            labels = None

        # Obtain samples
        # for label in labels:
        #     clabel = torch.full((1,), label, device=self.device)
        #     synthesized_img = self.sampler.synthesize_samples(clabel=clabel) # synthesize samples from the current model, with labels if conditional returns images that your model believes are likely for that specific class.
        #     synthesized_imgs.append(synthesized_img)

        synthesized_imgs = self.sampler.synthesize_samples(clabel=labels) # synthesize samples from the current model, with labels if conditional returns images that your model believes are likely for that specific class.
        #synthesized_imgs = torch.cat(synthesized_imgs, dim=0)
        # Predict energy score for all images
        inp_imgs = torch.cat([real_imgs, synthesized_imgs], dim=0)
        real_out, synthesized_out = self.cnn(inp_imgs).chunk(2, dim=0) # compute energy scores for real and synthesized images
        real_out, synthesized_out = -real_out, -synthesized_out # convert logits to energy scores by negating them

        # Calculate losses
        reg_loss = self.hparams.alpha * (real_out ** 2 + synthesized_out ** 2).mean() # L2 regularization loss
        cdiv_loss =  real_out.mean() - synthesized_out.mean() # Contrastive divergence loss
        loss_px = reg_loss + cdiv_loss # Total loss
        self.log('loss_regularization', reg_loss)
        self.log('loss_contrastive_divergence', cdiv_loss)
        self.log('loss_P(X)', loss_px)
        self.log('metrics_avg_real', real_out.mean())
        self.log('metrics_avg_synthesized', synthesized_out.mean())
        return loss_px

    def pyx_step(self, batch):
        # TODO (3.4): Implement p(y|x) step.
        # Here, we want to calculate the classification loss using the class logits infered by the neural network.
        real_imgs, labels = batch
        logits = self.cnn.get_logits(real_imgs) # get class logits for the real images
        classif_loss = torch.nn.functional.cross_entropy(logits, labels) # classification loss
        self.log('loss_classification or loss_P(Y|X)', classif_loss)
        loss_pyx = classif_loss
        return loss_pyx, logits # return classification loss and logits for metric calculation

    def training_step(self, batch, batch_idx):
        # Note: batch_idx just needed due to pytorch lightning
        # TODO (3.4): Implement joint density p(x,y) step using p(x) and p(y|x)
        # Here, we specify the update equation used to tune the model parameters.
        # Ideally, we only need to call the px_step() and pyx_step() methods and combine their loss terms to build up
        # the factorized joint density loss introduced by Gratwohl et al. .
        l_p_x = self.px_step(batch, ccond_sample=self.ccond_sample) # p(x) step loss
        l_p_y_given_x, _ = self.pyx_step(batch) # p(y|x) step loss
        loss = l_p_x + l_p_y_given_x # total loss is sum of both
        # Logging
        self.log('Training loss', loss)
        return loss

    def validation_step(self, batch, batch_idx, dataset_idx=None):
        # Note: batch_idx and dataset_idx not needed (just there for PyTorch
        # Lightning)
        # TODO (3.4) 
        real_imgs, labels = batch
        B = real_imgs.size(0)

        # ============================================================
        # (1) p(y | x) — Classification validation
        # ============================================================
        logits = self.cnn.get_logits(real_imgs)
        val_classif_loss = torch.nn.functional.cross_entropy(logits, labels)

        # Update metrics (TorchMetrics handles accumulation)
        self.valid_metrics.update(logits, labels)
        self.hp_metric.update(logits, labels)

        self.log('val_loss', val_classif_loss, prog_bar=True)

        # ============================================================
        # (2) p(x) — Energy / contrastive divergence validation
        # ============================================================
        # Conditional or unconditional sampling
        if self.ccond_sample:
        # pick ONE class for conditional sampling
            #class_id = labels[0].item()
            clabel = labels
        else:
            clabel = None

        synth_imgs = self.sampler.synthesize_samples(
            clabel=clabel,
            steps=20,
            step_size=10
        )

        inp_imgs = torch.cat([real_imgs, synth_imgs], dim=0)
        real_out, synth_out = self.cnn(inp_imgs).chunk(2, dim=0)

        # Convert logits → energies
        real_out, synth_out = -real_out, -synth_out

        val_cdiv = real_out.mean() - synth_out.mean()

        # ============================================================
        # Logging (THIS FIXES YOUR CHECKPOINT ERROR)
        # ============================================================
        self.log(
            'val_contrastive_divergence',
            val_cdiv,
            prog_bar=True,
            on_epoch=True
        )

        return val_classif_loss
    
    def on_validation_epoch_end(self):
        self.log_dict(self.valid_metrics.compute(), prog_bar=True)
        self.valid_metrics.reset()

        self.log(
            'val_MulticlassAveragePrecision',
            self.hp_metric.compute(),
            prog_bar=True
        )
        self.hp_metric.reset()
        

def run_training(args) -> pl.LightningModule:
    """
    Perform EBM/JEM training using a set of hyper-parameters

    Visualization can be either done showcasing different image states during synthesis or by showcasing the
    final results.

    :param args: hyper-parameter
    :return: pl.LightningModule: the trained model
    """
    # Hyper-parameters
    ckpt_dir = args.ckpt_dir
    data_dir = args.data_dir
    num_workers = args.num_workers  # 0 for Windows, can be set higher for linux
    batch_size = args.batch_size
    num_epochs = args.num_epochs
    num_classes = args.num_classes
    lr = args.lr
    lr_stepsize = args.lr_stepsize
    lr_gamma = args.lr_gamma
    alpha = args.alpha
    cbuffer_size = args.cbuffer_size
    ccond_sample = args.ccond_sample

    # Create checkpoint path if it doesn't exist yet
    os.makedirs(ckpt_dir, exist_ok=True)

    # Datasets & Dataloaders
    datasets: Dict[str, TransformTensorDataset] = get_datasets(data_dir)
    train_loader = data.DataLoader(datasets['train'], batch_size=batch_size, shuffle=True, drop_last=True,
                                   num_workers=num_workers, pin_memory=True)
    val_loader = data.DataLoader(datasets['val'], batch_size=batch_size, shuffle=False, drop_last=False,
                                 num_workers=num_workers)

    trainer = pl.Trainer(default_root_dir=ckpt_dir,
                         accelerator="gpu",
                         devices=1,
                         #gpus=1 if str(device).startswith("cuda") else 0,
                         max_epochs=num_epochs,
                         gradient_clip_val=0.1,
                         callbacks=[
                             ModelCheckpoint(save_weights_only=True, mode="min", monitor='val_contrastive_divergence',
                                             filename='val_condiv_{epoch}-{step}'),
                             ModelCheckpoint(save_weights_only=True, mode="max", monitor='val_MulticlassAveragePrecision',
                                             filename='val_mAP_{epoch}-{step}'),
                             ModelCheckpoint(save_weights_only=True, filename='last_{epoch}-{step}'),
                             LearningRateMonitor("epoch")
                         ])
    pl.seed_everything(42)
    model = JEM(num_epochs=num_epochs,
                img_shape=(1, 56, 56),
                batch_size=batch_size,
                num_classes=num_classes,
                hidden_features=32,  # size of the hidden dimension in the Shallow CNN model
                cbuffer_size=cbuffer_size,  # size of the reservoir for sampling (class-specific)
                ccond_sample=ccond_sample,  # Should we do class-conditional sampling?
                lr=lr,  # General Learning rate
                lr_gamma=lr_gamma,  # Multiplicative factor for exponential learning rate decay
                lr_stepsize=lr_stepsize,  # Step size for exponential learning rate decay
                alpha=alpha,  # L2 regularization of energy terms
                step_size_decay=1.0  # Multiplicative factor for SGLD step size decay)
                )
    trainer.fit(model, train_loader, val_loader)
    model = JEM.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
    return model


def run_generation(args, ckpt_path: Union[str, Path], conditional: bool = False):
    """
    With a trained model we can synthesize new examples from q_\theta using SGLD.

    :param args: hyper-parameter
    :param ckpt_path: local path to the trained checkpoint.
    :param conditional: flag to specify if we want to generate conditioned on a specific class label or not
    :return: None
    """
    model = JEM.load_from_checkpoint(ckpt_path)
    model.to(device)
    pl.seed_everything(42)

    def gen_imgs(model, clabel=None, step_size=10, batch_size=24, num_steps=256):
        model.eval()
        torch.set_grad_enabled(True)  # Tracking gradients for sampling necessary
        mcmc_sampler = MCMCSampler(model, model.img_shape, batch_size, model.num_classes)
        img = mcmc_sampler.synthesize_samples(clabel, steps=num_steps, step_size=step_size, return_img_per_step=True)
        torch.set_grad_enabled(False)
        model.train()
        return img

    k = 8 # number of different classes to sample
    bs = 8 # batch size for sampling   
    num_steps = 256
    conditional_labels = [1, 4, 5, 10, 17, 18, 39, 23] # specify which classes to sample from

    synth_imgs = []
    for label in tqdm.tqdm(conditional_labels):
        clabel = (torch.ones(bs) * label).type(torch.LongTensor).to(model.device) # 
        generated_imgs = gen_imgs(model, clabel=clabel if conditional else None, step_size=10, batch_size=bs, num_steps=num_steps).cpu()
        synth_imgs.append(generated_imgs[-1])

        # Visualize sampling process
        i = 0
        step_size = num_steps // 8
        imgs_to_plot = generated_imgs[step_size - 1::step_size, i]
        imgs_to_plot = torch.cat([generated_imgs[0:1, i], imgs_to_plot], dim=0)
        grid = torchvision.utils.make_grid(imgs_to_plot, nrow=imgs_to_plot.shape[0], normalize=True,
                                           value_range=(-1, 1), pad_value=0.5, padding=2)
        grid = grid.permute(1, 2, 0)
        plt.figure(figsize=(8, 8))
        plt.imshow(grid)
        plt.xlabel("Generation iteration")
        plt.xticks([(generated_imgs.shape[-1] + 2) * (0.5 + j) for j in range(8 + 1)],
                   labels=[1] + list(range(step_size, generated_imgs.shape[0] + 1, step_size)))
        plt.yticks([])
        plt.savefig(f"{'conditional' if conditional else 'unconditional'}_sample_label={label}.png")

    # Visualize end results
    grid = torchvision.utils.make_grid(torch.cat(synth_imgs), nrow=k, normalize=True, value_range=(-1, 1),
                                       pad_value=0.5,
                                       padding=2)
    grid = grid.permute(1, 2, 0)
    grid = grid[..., 0].numpy()
    plt.figure(figsize=(12, 24))
    plt.imshow(grid, cmap='Greys')
    plt.xticks([])
    plt.yticks([])
    plt.savefig(f"{'conditional' if conditional else 'unconditional'}_samples.png")


def run_evaluation(args, ckpt_path: Union[str, Path]):
    """
    Evaluate the predictive performance of the JEM model.
    :param args: hyper-parameter
    :param ckpt_path: local path to the trained checkpoint.
    :return: None
    """
    model = JEM.load_from_checkpoint(ckpt_path)
    model.to(device)
    pl.seed_everything(42)

    # Datasets & Dataloaders
    batch_size = args.batch_size
    data_dir = args.data_dir
    num_workers = args.num_workers
    datasets: Dict[str, TransformTensorDataset] = get_datasets(data_dir)

    # Test loader
    test_loader = data.DataLoader(datasets['test'], batch_size=batch_size, shuffle=False, drop_last=False,
                                  num_workers=num_workers)

    trainer = pl.Trainer(inference_mode=False) #gpus=1 if str(device).startswith("cuda") else 0)
    results = trainer.validate(model, dataloaders=test_loader)
    print(results)
    return results


def run_ood_analysis(args, ckpt_path: Union[str, Path]):
    """
    Run out-of-distribution (OOD) analysis. First, you evaluate the scores for the training samples (in-distribution),
    a random noise distribution, and two different distributions that share some resemblence with the training data.

    :param args: hyper-parameter
    :param ckpt_path: local path to the trained checkpoint.
    :return: None
    """
    model = JEM.load_from_checkpoint(ckpt_path)
    model.to(device)
    pl.seed_everything(42)

    # Datasets & Dataloaders
    batch_size = args.batch_size
    data_dir = args.data_dir
    num_workers = args.num_workers
    datasets: Dict[str, TransformTensorDataset] = get_datasets(data_dir)

    # Test loader
    test_loader = data.DataLoader(datasets['test'], batch_size=batch_size, shuffle=False, drop_last=False,
                                  num_workers=num_workers)
    # OOD loaders for OOD types a and b
    ood_ta_loader = data.DataLoader(datasets['ood_ta'], batch_size=batch_size, shuffle=False, drop_last=False,
                                    num_workers=num_workers)
    ood_tb_loader = data.DataLoader(datasets['ood_tb'], batch_size=batch_size, shuffle=False, drop_last=False,
                                    num_workers=num_workers)

    # create noise dataloader
    fake_imgs = torch.rand(4000, 1, 56, 56) * 2 - 1
    fake_labels = torch.randint(0, 42, (4000, 1, 56, 56))
    noise_dataset = data.TensorDataset(fake_imgs, fake_labels)
    noise_dataloader = data.DataLoader(noise_dataset)

    def get_scores(model, dataloader):
        scores = []
        for X, y in tqdm.tqdm(dataloader):
            X = X.cuda()
            energy = score_fn(model, X)
            scores.extend(energy)    
        return scores


    # TODO (3.6): Calculate and visualize the score distributions, e.g. with a histogram. Analyze whether we can
    #  visualy tell apart the different data distributions based on their assigned score.

    scores_test = get_scores(model, test_loader)
    scores_odd_a = get_scores(model, ood_ta_loader)
    scores_odd_b = get_scores(model, ood_tb_loader)
    scores_noise = get_scores(model, noise_dataloader)

    plt.figure()
    plt.hist(scores_test, bins=30, lw=3, ls='dashed', label="test", fc=(0, 0, 1, 0.5))
    plt.hist(scores_odd_a, bins=30, lw=3, ls='dashed', label="OOD type A", fc=(1, 0, 0, 0.5))
    plt.hist(scores_odd_b, bins=30, lw=3, ls='dashed', label="OOD type B", fc=(0, 1, 1, 0.5))
    plt.hist(scores_noise, bins=30, lw=3, ls='dashed', label="noise", fc=(1, 0, 1, 0.5))
    plt.legend()
    plt.xlabel("Score")
    plt.ylabel("Count")
    plt.savefig("test_ood.png")

    # TODO (3.6): Solve a binary classification on the soft scores and evaluate and AUROC and/or AUPRC score for
    #  discrimination between the training samples and one of the OOD distributions.
    # Convert score lists to numpy arrays
    scores_test = np.array(scores_test)
    scores_ood = np.array(scores_odd_a)   # use OOD Type A

    # Labels: ID = 0, OOD = 1
    y_true = np.concatenate([
        np.zeros(len(scores_test)),
        np.ones(len(scores_ood))
    ])

    # Scores (soft scores, no threshold)
    y_scores = np.concatenate([
        scores_test,
        scores_ood
    ])   

    # Calculate AUROC
    auroc = roc_auc_score(y_true, y_scores)
    print(f"AUROC (ID vs OOD Type A): {auroc:.4f}")

    # Calculate AUPRC
    auprc = average_precision_score(y_true, y_scores)
    print(f"AUPRC (ID vs OOD Type A): {auprc:.4f}")


if __name__ == '__main__':
    args = parse_args()

    print(args)

    # 1) Run training
    #run_training(args)

    # Unconditional model (trained WITHOUT labels)
    unconditional_ckpt_path = "saved_models/lightning_logs/version_0/checkpoints/last_epoch=119-step=42360.ckpt"

    # Conditional model (trained WITH labels)
    conditional_ckpt_path = "saved_models_old/lightning_logs/version_0/checkpoints/last_epoch=119-step=42360.ckpt"
    # ckpt_path: str = ""

    # # Classification performance
    #run_evaluation(args, conditional_ckpt_path)

    # Image synthesis (ONLY unconditional model)
    #run_generation(args, unconditional_ckpt_path, conditional=False)

    # class-conditional generation
    #run_generation(args, conditional_ckpt_path, conditional=True)

    # # OOD Analysis
    run_ood_analysis(args, unconditional_ckpt_path)
