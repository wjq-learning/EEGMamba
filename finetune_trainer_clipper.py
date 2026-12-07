import copy
import csv
import os
from timeit import default_timer as timer

import numpy as np
import torch
from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss, MSELoss
from tqdm import tqdm

from finetune_evaluator_clipper import Evaluator
from training_checkpoint_clipper import (
    atomic_torch_save,
    capture_rng_state,
    restore_rng_state,
)


class Trainer(object):
    def __init__(self, params, data_loader, model):
        self.params = params
        self.data_loader = data_loader

        self.val_eval = Evaluator(params, self.data_loader['val'])
        self.test_eval = Evaluator(params, self.data_loader['test'])

        self.model = model.cuda()
        if self.params.downstream_dataset in ['FACED', 'SEED-V', 'PhysioNet-MI', 'ISRUC', 'BCIC2020-3', 'TUEV', 'BCIC-IV-2a']:
            self.criterion = CrossEntropyLoss(label_smoothing=self.params.label_smoothing).cuda()
        elif self.params.downstream_dataset in ['SHU-MI', 'CHB-MIT', 'Mumtaz2016', 'MentalArithmetic', 'TUAB']:
            self.criterion = BCEWithLogitsLoss().cuda()
        elif self.params.downstream_dataset == 'SEED-VIG':
            self.criterion = MSELoss().cuda()

        self.best_model_states = None

        backbone_params = []
        other_params = []
        for name, param in self.model.named_parameters():
            if "backbone" in name:
                backbone_params.append(param)

                if params.frozen:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
            else:
                other_params.append(param)

        if self.params.optimizer == 'AdamW':
            if self.params.multi_lr: # set different learning rates for different modules
                self.optimizer = torch.optim.AdamW([
                    {'params': backbone_params, 'lr': self.params.lr},
                    {'params': other_params, 'lr': self.params.lr * 5}
                ], weight_decay=self.params.weight_decay)
            else:
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.params.lr,
                                                   weight_decay=self.params.weight_decay)
        else:
            if self.params.multi_lr:
                self.optimizer = torch.optim.SGD([
                    {'params': backbone_params, 'lr': self.params.lr},
                    {'params': other_params, 'lr': self.params.lr * 5}
                ],  momentum=0.9, weight_decay=self.params.weight_decay)
            else:
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.params.lr, momentum=0.9,
                                                 weight_decay=self.params.weight_decay)

        self.data_length = len(self.data_loader['train'])
        self.optimizer_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.params.epochs * self.data_length, eta_min=1e-6
        )
        print(self.model)

    def save_metrics_csv(self, metrics_history):
        os.makedirs(self.params.model_dir, exist_ok=True)

        csv_path = os.path.join(
            self.params.model_dir,
            'training_metrics.csv'
        )

        temp_path = csv_path + '.tmp'

        fieldnames = [
            'epoch',
            'training_loss',
            'val_balanced_accuracy',
            'val_kappa',
            'val_weighted_f1',
            'backbone_lr',
            'classifier_lr',
            'epoch_duration_seconds',
            'is_best',
        ]

        with open(temp_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metrics_history)

        os.replace(temp_path, csv_path)

        print('Training metrics saved to:', csv_path)

    def save_training_checkpoint(
        self,
        completed_epoch,
        best_epoch,
        acc_best,
        kappa_best,
        f1_best,
        cm_best,
        metrics_history,
    ):
        checkpoint = {
            'format_version': 1,
            'epoch': completed_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.optimizer_scheduler.state_dict(),
            'best_model_state_dict': self.best_model_states,
            'best_epoch': best_epoch,
            'best_acc': float(acc_best),
            'best_kappa': float(kappa_best),
            'best_f1': float(f1_best),
            'best_cm': cm_best.tolist() if cm_best is not None else None,
            'rng_state': capture_rng_state(),
            'training_config': dict(vars(self.params)),
            'batches_per_epoch': self.data_length,
            'metrics_history': metrics_history,
        }

        checkpoint_path = os.path.join(
            self.params.model_dir,
            'latest_checkpoint.pth'
        )

        atomic_torch_save(checkpoint, checkpoint_path)

        print('Training checkpoint saved to:', checkpoint_path)

    def load_training_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(
            checkpoint_path,
            map_location='cpu',
            weights_only=True,
        )

        if checkpoint.get('format_version') != 1:
            raise ValueError('Unsupported checkpoint format')

        saved_config = checkpoint['training_config']
        current_config = vars(self.params)

        ignored_fields = {
            'resume',
            'stop_after_epoch',
            'skip_test',
            'cuda',
        }

        for key, saved_value in saved_config.items():
            if key in ignored_fields:
                continue

            if current_config.get(key) != saved_value:
                raise ValueError(
                    f'Configuration mismatch for {key}: '
                    f'saved={saved_value}, '
                    f'current={current_config.get(key)}'
                )

        if checkpoint['batches_per_epoch'] != self.data_length:
            raise ValueError('Training batches per epoch have changed')

        completed_epoch = checkpoint['epoch']

        if not 1 <= completed_epoch <= self.params.epochs:
            raise ValueError('Invalid completed epoch in checkpoint')

        if not 1 <= checkpoint['best_epoch'] <= completed_epoch:
            raise ValueError('Invalid best epoch in checkpoint')

        expected_epochs = list(range(1, completed_epoch + 1))
        recorded_epochs = [
            row['epoch'] for row in checkpoint['metrics_history']
        ]

        if recorded_epochs != expected_epochs:
            raise ValueError('Invalid checkpoint metrics history')

        if (
            self.params.stop_after_epoch is not None
            and self.params.stop_after_epoch <= completed_epoch
        ):
            raise ValueError(
                'Stopping epoch must be greater than completed epoch'
            )

        self.model.load_state_dict(
            checkpoint['model_state_dict'],
            strict=True,
        )

        self.optimizer.load_state_dict(
            checkpoint['optimizer_state_dict']
        )

        self.optimizer_scheduler.load_state_dict(
            checkpoint['scheduler_state_dict']
        )

        self.best_model_states = checkpoint['best_model_state_dict']

        best_path = os.path.join(
            self.params.model_dir,
            'best_model.pth'
        )

        atomic_torch_save(self.best_model_states, best_path)

        restore_rng_state(checkpoint['rng_state'])

        print('Training checkpoint loaded from:', checkpoint_path)
        print('Completed epochs:', completed_epoch)
        print('Best validation epoch:', checkpoint['best_epoch'])
        print('Best validation kappa:', checkpoint['best_kappa'])

        return checkpoint

    def train_for_multiclass(self):
        f1_best = 0
        kappa_best = 0
        acc_best = 0
        cm_best = None
        best_f1_epoch = 0
        metrics_history = []
        start_epoch = 0

        if self.params.downstream_dataset == 'PhysioNet-MI':
            resume_path = getattr(self.params, 'resume', None)
            model_dir = self.params.model_dir

            if resume_path is None:
                if (
                    os.path.exists(model_dir)
                    and (
                        not os.path.isdir(model_dir)
                        or os.listdir(model_dir)
                    )
                ):
                    raise FileExistsError(
                        f'Experiment directory is not empty: {model_dir}. '
                        'Use --resume or choose a new --model_dir.'
                    )
            else:
                if not os.path.isfile(resume_path):
                    raise FileNotFoundError(
                        f'Resume checkpoint not found: {resume_path}'
                    )

                expected_path = os.path.join(
                    model_dir, 'latest_checkpoint.pth'
                )

                if os.path.realpath(resume_path) != os.path.realpath(
                    expected_path
                ):
                    raise ValueError(
                        'Resume must use latest_checkpoint.pth '
                        'from the current experiment directory'
                    )

        if (
            self.params.downstream_dataset == 'PhysioNet-MI'
            and getattr(self.params, 'resume', None) is not None
        ):
            checkpoint = self.load_training_checkpoint(
                self.params.resume
            )

            start_epoch = checkpoint['epoch']
            best_f1_epoch = checkpoint['best_epoch']
            acc_best = checkpoint['best_acc']
            kappa_best = checkpoint['best_kappa']
            f1_best = checkpoint['best_f1']

            cm_best = (
                np.array(checkpoint['best_cm'])
                if checkpoint['best_cm'] is not None
                else None
            )

            metrics_history = checkpoint['metrics_history']

            self.save_metrics_csv(metrics_history)

            del checkpoint

            print(
                f'Resuming training: {start_epoch} of '
                f'{self.params.epochs} epochs already completed'
            )

        for epoch in range(start_epoch, self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            for x, y in tqdm(self.data_loader['train'], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                pred = self.model(x)
                if self.params.downstream_dataset == 'ISRUC':
                    print(x)
                    loss = self.criterion(pred.transpose(1, 2), y)
                else:
                    loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.data.cpu().numpy())
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()

            with torch.no_grad():
                acc, kappa, f1, cm = self.val_eval.get_metrics_for_multiclass(self.model)
                print(
                    "Epoch {} : Training Loss: {:.5f}, acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                        epoch + 1,
                        np.mean(losses),
                        acc,
                        kappa,
                        f1,
                        optim_state['param_groups'][0]['lr'],
                        (timer() - start_time) / 60
                    )
                )
                print(cm)
                is_best = self.best_model_states is None or kappa > kappa_best

                if is_best:
                    print("kappa increasing....saving weights !! ")
                    print("Val Evaluation: acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}".format(
                        acc,
                        kappa,
                        f1,
                    ))
                    best_f1_epoch = epoch + 1
                    acc_best = acc
                    kappa_best = kappa
                    f1_best = f1
                    cm_best = cm
                    self.best_model_states = copy.deepcopy(self.model.state_dict())

                    if self.params.downstream_dataset == 'PhysioNet-MI':
                        os.makedirs(self.params.model_dir, exist_ok=True)
                        best_path = os.path.join(
                            self.params.model_dir, 'best_model.pth'
                        )
                        temp_path = best_path + '.tmp'
                        torch.save(self.best_model_states, temp_path)
                        os.replace(temp_path, best_path)
                        print('Best model saved to:', best_path)

            if self.params.downstream_dataset == 'PhysioNet-MI':
                learning_rates = [
                    float(group['lr'])
                    for group in self.optimizer.param_groups
                ]

                metrics_history.append({
                    'epoch': epoch + 1,
                    'training_loss': float(np.mean(losses)),
                    'val_balanced_accuracy': float(acc),
                    'val_kappa': float(kappa),
                    'val_weighted_f1': float(f1),
                    'backbone_lr': learning_rates[0],
                    'classifier_lr': learning_rates[-1],
                    'epoch_duration_seconds': float(timer() - start_time),
                    'is_best': bool(is_best),
                })

                self.save_training_checkpoint(
                    completed_epoch=epoch + 1,
                    best_epoch=best_f1_epoch,
                    acc_best=acc_best,
                    kappa_best=kappa_best,
                    f1_best=f1_best,
                    cm_best=cm_best,
                    metrics_history=metrics_history,
                )

                self.save_metrics_csv(metrics_history)

                stop_after_epoch = getattr(
                    self.params, 'stop_after_epoch', None
                )

                if (
                    stop_after_epoch is not None
                    and epoch + 1 >= stop_after_epoch
                ):
                    print(
                        f'Controlled stop after epoch {epoch + 1}'
                    )
                    print(
                        'Training state saved successfully. '
                        'Resume using --resume.'
                    )
                    print(
                        'Final test evaluation skipped.'
                    )
                    return

        self.model.load_state_dict(self.best_model_states)

        if (self.params.downstream_dataset == 'PhysioNet-MI'
                and getattr(self.params, 'skip_test', False)):
            print('Final test evaluation skipped.')
            return

        with torch.no_grad():
            print("***************************Test************************")
            acc, kappa, f1, cm = self.test_eval.get_metrics_for_multiclass(self.model)
            print("***************************Test results************************")
            print(
                "Test Evaluation: acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}".format(
                    acc,
                    kappa,
                    f1,
                )
            )
            print(cm)
            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
            model_path = self.params.model_dir + "/epoch{}_acc_{:.5f}_kappa_{:.5f}_f1_{:.5f}.pth".format(best_f1_epoch, acc, kappa, f1)
            torch.save(self.model.state_dict(), model_path)
            print("model save in " + model_path)

    def train_for_binaryclass(self):
        acc_best = 0
        roc_auc_best = 0
        pr_auc_best = 0
        cm_best = None
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            for x, y in tqdm(self.data_loader['train'], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                pred = self.model(x)

                loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.data.cpu().numpy())
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()

            with torch.no_grad():
                acc, pr_auc, roc_auc, cm = self.val_eval.get_metrics_for_binaryclass(self.model)
                print(
                    "Epoch {} : Training Loss: {:.5f}, acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                        epoch + 1,
                        np.mean(losses),
                        acc,
                        pr_auc,
                        roc_auc,
                        optim_state['param_groups'][0]['lr'],
                        (timer() - start_time) / 60
                    )
                )
                print(cm)
                if roc_auc > roc_auc_best:
                    print("roc_auc increasing....saving weights !! ")
                    print("Val Evaluation: acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}".format(
                        acc,
                        pr_auc,
                        roc_auc,
                    ))
                    best_f1_epoch = epoch + 1
                    acc_best = acc
                    pr_auc_best = pr_auc
                    roc_auc_best = roc_auc
                    cm_best = cm
                    self.best_model_states = copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(self.best_model_states)
        with torch.no_grad():
            print("***************************Test************************")
            acc, pr_auc, roc_auc, cm = self.test_eval.get_metrics_for_binaryclass(self.model)
            print("***************************Test results************************")
            print(
                "Test Evaluation: acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}".format(
                    acc,
                    pr_auc,
                    roc_auc,
                )
            )
            print(cm)
            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
            model_path = self.params.model_dir + "/epoch{}_acc_{:.5f}_pr_{:.5f}_roc_{:.5f}.pth".format(best_f1_epoch, acc, pr_auc, roc_auc)
            torch.save(self.model.state_dict(), model_path)
            print("model save in " + model_path)

    def train_for_regression(self):
        corrcoef_best = 0
        r2_best = 0
        rmse_best = 0
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            for x, y in tqdm(self.data_loader['train'], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                pred = self.model(x)
                loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.data.cpu().numpy())
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()

            with torch.no_grad():
                corrcoef, r2, rmse = self.val_eval.get_metrics_for_regression(self.model)
                print(
                    "Epoch {} : Training Loss: {:.5f}, corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                        epoch + 1,
                        np.mean(losses),
                        corrcoef,
                        r2,
                        rmse,
                        optim_state['param_groups'][0]['lr'],
                        (timer() - start_time) / 60
                    )
                )
                if r2 > r2_best:
                    print("r2 increasing....saving weights !! ")
                    print("Val Evaluation: corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}".format(
                        corrcoef,
                        r2,
                        rmse,
                    ))
                    best_r2_epoch = epoch + 1
                    corrcoef_best = corrcoef
                    r2_best = r2
                    rmse_best = rmse
                    self.best_model_states = copy.deepcopy(self.model.state_dict())

        self.model.load_state_dict(self.best_model_states)
        with torch.no_grad():
            print("***************************Test************************")
            corrcoef, r2, rmse = self.test_eval.get_metrics_for_regression(self.model)
            print("***************************Test results************************")
            print(
                "Test Evaluation: corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}".format(
                    corrcoef,
                    r2,
                    rmse,
                )
            )

            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
            model_path = self.params.model_dir + "/epoch{}_corrcoef_{:.5f}_r2_{:.5f}_rmse_{:.5f}.pth".format(best_r2_epoch, corrcoef, r2, rmse)
            torch.save(self.model.state_dict(), model_path)
            print("model save in " + model_path)