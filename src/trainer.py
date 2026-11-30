import os
import wandb
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import sys
from src.domains.cldc.error_categorization import (
    PassiveClassifier,
    ErrorDataset,
)

class Trainer:
    def __init__(self, args):
        self.args = args 
        self.device = torch.device(args.device)
        self.loss_fn = nn.CrossEntropyLoss()

    def train(self):
        # one profile json per student; split by student (not by error), so test students are unseen
        dataset_path = self.args.dataset_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "data", self.args.domain
        )

        human_list = os.listdir(dataset_path)

        train_humans, test_humans = train_test_split(
            human_list,
            train_size=self.args.train_frac,
            test_size=self.args.test_frac,
            random_state=self.args.seed,
        )

        print(f"the set of train humans is {train_humans}")
        print(f"the set of test humans is {test_humans}")


        feature_kwargs = dict(
            use_pose_features=self.args.use_pose_features,
            use_err_duration_feat=self.args.use_err_duration_feat,
            use_phase_feat=self.args.use_phase_feat,
            use_intervention_feat=self.args.use_intervention_feat,
            pose_history_size=self.args.pose_history_size,
            use_time_elapsed_feat=self.args.use_time_elapsed_feat,
            use_error_events=self.args.use_error_events,
        )


        train_set = ErrorDataset(dataset_path, train_humans, **feature_kwargs)
        train_loader = DataLoader(train_set, batch_size=self.args.batch_size, shuffle=True)

        test_set = ErrorDataset(dataset_path, test_humans, **feature_kwargs)
        test_loader = DataLoader(test_set, batch_size=self.args.batch_size, shuffle=True)


        device = self.device

        if self.args.classifier_function == 'linear':
            # feature dim is read from the first sample, so it always matches the enabled feature flags
            feature_dim = train_set[0][0].shape[-1]
            clf = PassiveClassifier(num_classes=2, feature_dim=feature_dim).to(device)
        else:
            raise ValueError(f"Classifier function {self.args.classifier_function} is not defined!")

        optimizer = torch.optim.Adam(clf.parameters(), lr=self.args.lr)

        print(f"size of train dataset (i.e. number of frames with error) is {len(train_set)}")

        print(f"Feature vector dimension is {feature_dim}")
        
        for epoch in range(self.args.num_epochs):
            # collect all metrics of this epoch and log them once, so wandb step == epoch
            metrics = {}

            if epoch % self.args.train_acc_compute_freq == 0:
                train_acc, _ = self.error_accuracy(clf, train_loader)
                print(f"train accuracy at epoch {epoch} is {train_acc}")
                metrics["train_acc"] = train_acc

            if epoch % self.args.test_acc_compute_freq == 0:
                test_acc, _ = self.error_accuracy(clf, test_loader)
                print(f"test accuracy at epoch {epoch} is {test_acc}")
                metrics["test_acc"] = test_acc

            if epoch % self.args.test_loss_compute_freq == 0:
                _, test_loss = self.error_accuracy(clf, test_loader)
                print(f"test loss at epoch {epoch} is {test_loss}")
                metrics["test_loss"] = test_loss


            epoch_loss = 0.0
            for feats, labels in train_loader:
                loss = self.loss_fn(clf(feats.to(device)), labels.to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * feats.size(0)

            print(f"epoch {epoch + 1}/{self.args.num_epochs} loss: {epoch_loss / len(train_set):.4f}")
            metrics["train_loss"] = epoch_loss / len(train_set)
            wandb.log(metrics, step=epoch)


        # compute final train and test accuracies after training is completed
        
        train_acc, _ = self.error_accuracy(clf, train_loader)
        test_acc, test_loss = self.error_accuracy(clf, test_loader)

        # final values go to the step after the last epoch, so steps stay increasing
        wandb.log(
            {"train_acc": train_acc, "test_acc": test_acc, "test_loss": test_loss},
            step=self.args.num_epochs,
        )

        print(f"train accuracy: {train_acc:.3f}")
        print(f"test accuracy: {test_acc:.3f}")
        print(f"test loss: {test_loss:.4f}")

        return clf


    def error_accuracy(self, passive_clf, loader):
        correct = 0
        total_loss = 0.0
        with torch.no_grad():
            for feats, labels in loader:
                labels = labels.to(self.device)
                pred = passive_clf(feats.to(self.device))
                total_loss += self.loss_fn(pred, labels).item() * feats.size(0)
                correct += (
                    (pred.argmax(dim=1) == labels.argmax(dim=1)).sum().item()
                )
        n = len(loader.dataset)
        return correct / n, total_loss / n