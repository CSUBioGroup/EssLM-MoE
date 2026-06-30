import gc
import os, random, torch, pickle
import numpy as np
from sklearn.model_selection import KFold
import torch.nn.functional as F
from torch import nn
from sklearn import metrics
from imblearn.under_sampling import RandomUnderSampler
from model_moe import ourModel
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
import matplotlib.pyplot as plt
from tqdm import tqdm
import logging
from collections import Counter
from torch.optim.lr_scheduler import ReduceLROnPlateau, LambdaLR, CosineAnnealingLR
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import ParameterGrid
from torch.utils.tensorboard import SummaryWriter

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:30"
if hasattr(torch.cuda, 'empty_cache'):
    torch.cuda.empty_cache()

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(device)
logging.basicConfig(filename='mine.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
final_path = 'final_protein_data_wocut.pkl'


class MySampler(torch.utils.data.sampler.Sampler):
    def __init__(self, indices, shuffle_each_epoch=True):
        self.indices = indices
        self.shuffle_each_epoch = shuffle_each_epoch

    def __iter__(self):
        if self.shuffle_each_epoch:
            return iter(np.random.permutation(self.indices))
        else:
            return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class ProteinDataset(Dataset):
    def __init__(self, A_data, B_data, C_data, labels):
        self.A_data = A_data
        self.B_data = B_data
        self.C_data = C_data
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        A = self.A_data[idx]
        B = self.B_data[idx]
        C = self.C_data[idx]
        label = self.labels[idx]
        return A, B, C, label


def initialize_model(model):
    """
    Initialize Model Weights
    """
    for module in model.modules():
        if isinstance(module, nn.Conv1d):
            # He initialization works well with ReLU activation (Conv layers usually followed by a ReLU)
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Linear):
            # Xavier initialization for linear layers
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.MultiheadAttention):
            # Initialize MultiheadAttention to small values to prevent early saturation (e.g., softmax)
            # A small constant can work, but let's try with normal as an alternative here
            nn.init.normal_(module.in_proj_weight, std=0.02)  # 'in_proj_weight' is part of MultiheadAttention
            if module.in_proj_bias is not None:
                nn.init.constant_(module.in_proj_bias, 0)


def load_feature(feature):
    path = 'data/final_' + feature + '_data1.pkl'
    with open(path, 'rb') as f:
        train, test = pickle.load(f)

    return train, test


def save_fpr_tpr(path, fpr, tpr, auc):
    with open(path, 'wb') as f:
        pickle.dump({
            'fpr': fpr,
            'tpr': tpr,
            'auc': auc
        }, f)
        print("fpr_tpr saved")


def save_pre_rec(path, pre, rec, aupr):
    with open(path, 'wb') as f:
        pickle.dump({
            'pre': pre,
            'rec': rec,
            'aupr': aupr
        }, f)
        print("pre_rec saved")


def best_acc_thr(y_true, y_score):
    """ Calculate the best threshold with acc """
    best_thr = 0.5
    best_acc = 0
    for thr in range(1, 100):
        thr /= 100
        acc, f1, pre, rec, mcc, AUC, AUPR, _, _, _, _ = compute_metrics(y_true, y_score, thr)
        if acc > best_acc:
            best_acc = acc
            best_thr = thr
    return best_thr, best_acc


def compute_metrics(all_trues, all_scores, threshold=0.5):
    all_preds = (all_scores >= threshold)

    acc = metrics.accuracy_score(all_trues, all_preds)
    pre = metrics.precision_score(all_trues, all_preds)
    rec = metrics.recall_score(all_trues, all_preds)
    f1 = metrics.f1_score(all_trues, all_preds)
    mcc = metrics.matthews_corrcoef(all_trues, all_preds)
    fpr, tpr, _ = metrics.roc_curve(all_trues, all_scores)
    AUC = metrics.auc(fpr, tpr)
    p, r, _ = metrics.precision_recall_curve(all_trues, all_scores)
    AUPR = metrics.auc(r, p)

    return acc, f1, pre, rec, mcc, AUC, AUPR, fpr, tpr, p, r


def train_epoch(model, train_iter, optimizer, loss, scheduler):
    # Model on train mode
    model.train()

    all_trues = []
    all_scores = []
    losses, sample_num = 0.0, 0

    progress_bar = tqdm(total=len(train_iter), desc="Training Progress", dynamic_ncols=False, leave=True)

    for batch_idx, (onto1, prot1, esm1, y1) in enumerate(train_iter):
        sample_num += y1.size(0)

        onto, prot, esm, y = onto1.to(device), prot1.to(device), esm1.to(device), y1.to(device)
        del onto1, prot1, esm1, y1
        gc.collect()

        # compute output
        output, loss_expert = model(onto, prot, esm)
        output = output.view(-1)

        # calculate and record loss
        loss_batch = loss(output, y)
        losses += loss_batch.item() + loss_expert.item()
        loss_batch += loss_expert
        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss_batch.backward()
        optimizer.step()

        output = nn.Sigmoid()(output)

        all_trues.append(y.data.cpu().numpy())
        all_scores.append(output.data.cpu().numpy())

        progress_bar.n = batch_idx + 1
        progress_bar.refresh()  # 只更新数据，不重新绘制

    scheduler.step()

    all_trues = np.concatenate(all_trues, axis=0)
    all_scores = np.concatenate(all_scores, axis=0)
    acc, f1, pre, rec, mcc, AUC, AUPR, _, _, _, _ = compute_metrics(all_trues, all_scores)

    return losses / sample_num, acc, f1, pre, rec, mcc, AUC, AUPR


def eval_epoch(model, eval_iter, loss):
    # Model on eval mode
    model.eval()

    all_trues = []
    all_scores = []
    losses, sample_num = 0.0, 0
    progress_bar = tqdm(total=len(eval_iter), desc="Validation Progress", dynamic_ncols=False, leave=True)

    for batch_idx, (onto1, prot1, esm1, y1) in enumerate(eval_iter):
        sample_num += y1.size(0)
        onto, prot, esm, y = onto1.to(device), prot1.to(device), esm1.to(device), y1.to(device)
        del onto1, prot1, esm1, y1
        gc.collect()

        # Create vaiables
        with torch.no_grad():
            onto_var = torch.autograd.Variable(onto.float()).to(device)
            prot_var = torch.autograd.Variable(prot.float()).to(device)
            esm_var = torch.autograd.Variable(esm.float()).to(device)
            y_var = torch.autograd.Variable(y.float()).to(device)

        # compute output
        output, loss_expert = model(onto_var, prot_var, esm_var, train=False)
        output = output.view(-1)

        # compute loss and record loss
        loss_batch = loss(output, y_var)
        losses += loss_batch.item() + loss_expert.item()

        # y_var = nn.Sigmoid()(y_var)
        output = nn.Sigmoid()(output)

        all_trues.append(y_var.data.cpu().numpy())
        all_scores.append(output.data.cpu().numpy())

        progress_bar.n = batch_idx + 1
        progress_bar.refresh()  # 只更新数据，不重新绘制

    all_trues = np.concatenate(all_trues, axis=0)
    all_scores = np.concatenate(all_scores, axis=0)

    acc, f1, pre, rec, mcc, AUC, AUPR, fpr, tpr, p, r = compute_metrics(all_trues, all_scores)

    return losses / sample_num, acc, f1, pre, rec, mcc, AUC, AUPR, fpr, tpr, p, r, all_scores, all_trues


def train(model, model_n, X_onto_resampled, X_onto_test, X_prot_resampled, X_prot_test,
          X_esm_resampled, X_esm_test, y_resampled, y_test, save, result_file, epoch_num, batch_size, lr,
          optimizer_name, T=10, run_name=''):
    final_fpr_tpr_path = 'final_fpr_tpr.pkl'
    final_pre_rec_path = 'final_pre_rec.pkl'

    # 创建训练和验证数据集
    train_dataset = ProteinDataset(X_onto_resampled, X_prot_resampled, X_esm_resampled, y_resampled)
    test_dataset = ProteinDataset(X_onto_test, X_prot_test, X_esm_test, y_test)
    del X_prot_resampled, X_esm_resampled, X_onto_test, X_prot_test, X_esm_test, y_test
    gc.collect()

    # train_iter = DataLoader(train_dataset, batch_size, shuffle=True)
    test_iter = DataLoader(test_dataset, batch_size, shuffle=False)

    # Optimizer and loss
    if optimizer_name == 'Adam':
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.0001)
    else:
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.01)

    scheduler3 = CosineAnnealingLR(optimizer, T_max=T, eta_min=0.000001)

    # Train and validation using 5-fold cross validation
    val_auprs, test_auprs = [], []
    val_aucs, test_aucs = [], []
    test_trues, kfold_test_scores = [], []
    kfold = 5
    patience = 20
    skf = StratifiedKFold(n_splits=kfold, random_state=seed, shuffle=True)
    for i, (train_index, val_index) in enumerate(skf.split(X_onto_resampled.cpu(), y_resampled.cpu())):
        print(f'\nStart training CV fold {i + 1}:')

        train_sampler, val_sampler = MySampler(train_index), MySampler(val_index)
        # if i + 1 != 5 :
        #     continue
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, shuffle=False)
        val_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=val_sampler, shuffle=False)

        initialize_model(model)
        count = 0
        best_val_aupr, best_test_aupr = .0, .0
        best_val_auc, best_test_auc = .0, .0
        best_test_scores = []
        best_model = model

        num_ess = torch.sum(y_resampled[train_index] == 1)
        num_noness = torch.sum(y_resampled[train_index] == 0)
        pos_weight = float(num_noness / num_ess) if num_ess > 0 else 1.0
        del num_ess, num_noness
        gc.collect()
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight])).to(device)

        progress_bar = tqdm(total=epoch_num, desc="Training Epochs", dynamic_ncols=False, leave=True)

        for epoch in range(epoch_num):
            train_loss, train_acc, train_f1, train_pre, train_rec, train_mcc, train_auc, train_aupr = train_epoch(
                model=model,
                train_iter=train_loader,
                optimizer=optimizer,
                loss=loss,
                scheduler=scheduler3
            )

            val_loss, val_acc, val_f1, val_pre, val_rec, val_mcc, val_auc, val_aupr, val_fpr, val_tpr, val_p, val_r, val_scores, _ = eval_epoch(
                model=model,
                eval_iter=val_loader,
                loss=loss,
            )


            res = '\t'.join([
                '\nEpoch [%d/%d]' % (epoch + 1, epoch_num),
                '\nTraining set',
                'loss:%0.5f' % train_loss,
                'accuracy:%0.6f' % train_acc,
                'f-score:%0.6f' % train_f1,
                'precision:%0.6f' % train_pre,
                'recall:%0.6f' % train_rec,
                'mcc:%0.6f' % train_mcc,
                'auc:%0.6f' % train_auc,
                'aupr:%0.6f' % train_aupr,
                '\nValidation set',
                'loss:%0.5f' % val_loss,
                'accuracy:%0.6f' % val_acc,
                'f-score:%0.6f' % val_f1,
                'precision:%0.6f' % val_pre,
                'recall:%0.6f' % val_rec,
                'mcc:%0.6f' % val_mcc,
                'auc:%0.6f' % val_auc,
                'aupr:%0.6f' % val_aupr,
            ])

            print(res)

            progress_bar.n = epoch + 1
            progress_bar.refresh()

            if val_auc > best_val_auc:
                count = 0
                best_model = model
                best_val_auc = val_auc
                best_val_aupr = val_aupr
                print("!!!Get better model with valid AUC:{:.6f}. ".format(val_auc))

            else:
                count += 1
                if count >= patience:
                    test_loss, acc, f1, pre, rec, mcc, auc, aupr, fpr, tpr, p, r, test_scores, test_trues = eval_epoch(
                        model=model,
                        eval_iter=test_iter,
                        loss=loss,
                    )

                    test_res = '\t'.join([
                        '\nTesting set',
                        'loss:%0.5f' % test_loss,
                        'accuracy:%0.6f' % acc,
                        'f-score:%0.6f' % f1,
                        'precision:%0.6f' % pre,
                        'recall:%0.6f' % rec,
                        'mcc:%0.6f' % mcc,
                        'auc:%0.6f' % auc,
                        'aupr:%0.6f' % aupr
                    ])
                    print(test_res)

                    best_test_auc = auc
                    best_test_aupr = aupr

                    best_test_scores = test_scores
                    torch.save(best_model, os.path.join(save, 'model_{}_{:.3f}_{:.3f}.pkl'.format(i + 1, best_test_auc,
                                                                                                  best_test_aupr)))
                    print(f'Fold {i + 1} training done!!!\n')
                    break

        val_auprs.append(best_val_aupr)
        test_auprs.append(best_test_aupr)
        val_aucs.append(best_val_auc)
        test_aucs.append(best_test_auc)
        kfold_test_scores.append(best_test_scores)
        # break

    for i, (test_auc, test_aupr) in enumerate(zip(test_aucs, test_auprs)):
        print('Fold {}: test AUC:{:.6f}   test AUPR:{:.6f}.'.format(i + 1, test_auc, test_aupr))

    final_test_scores = np.sum(np.array(kfold_test_scores), axis=0) / kfold

    best_acc_threshold, best_acc = best_acc_thr(test_trues, final_test_scores)
    logging.info('The best acc threshold is {:.2f} with the best acc({:.3f}).'.format(best_acc_threshold, best_acc))
    print('The best acc threshold is {:.2f} with the best acc({:.3f}).'.format(best_acc_threshold, best_acc))

    (final_acc, final_f1, final_pre, final_rec,
     final_mcc, final_AUC, final_AUPR, final_fpr, final_tpr, final_p, final_r) = compute_metrics(test_trues,
                                                                                                 final_test_scores,
                                                                                                 best_acc_threshold)

    save_fpr_tpr(final_fpr_tpr_path, final_fpr, final_tpr, final_AUC)
    save_pre_rec(final_pre_rec_path, final_p, final_r, final_AUPR)

    # metrics_logger.plot()
    return final_acc, final_f1, final_pre, final_rec, final_mcc, final_AUC, final_AUPR, final_fpr, final_tpr


def train_models(X_onto_train, y_onto_train, X_onto_test, y_onto_test,
                 X_prot_train, X_prot_test,
                 X_esm_train, X_esm_test,
                 Model, k, epoch_num, batch_size, lr, save, result_file, train_device=device, optimizer='Adam', T=10,
                 run_name=''):
    shapes = X_onto_train.shape
    n_model = 0
    # initial weight

    X_onto_resampled = X_onto_train.float()
    del X_onto_train
    gc.collect()
    X_prot_resampled = X_prot_train.float()
    del X_prot_train
    gc.collect()
    X_esm_resampled = X_esm_train.float()
    del X_esm_train
    gc.collect()
    X_esm_resampled_test = X_esm_test.float()
    del X_esm_test
    gc.collect()
    X_prot_resampled_test = X_prot_test.float()
    del X_prot_test
    gc.collect()
    X_onto_resampled_test = X_onto_test.float()
    del X_onto_test
    gc.collect()
    y_resampled = y_onto_train.float()
    del y_onto_train
    gc.collect()
    y_test = y_onto_test.float()
    del y_onto_test
    gc.collect()

    model = Model.to(device)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight.data)

    # train
    new_acc, new_f1, new_pre, new_rec, new_mcc, new_auc, new_aupr, new_fpr, new_tpr = train(model, n_model,
                                                                                            X_onto_resampled,
                                                                                            X_onto_resampled_test,
                                                                                            X_prot_resampled,
                                                                                            X_prot_resampled_test,
                                                                                            X_esm_resampled,
                                                                                            X_esm_resampled_test,
                                                                                            y_resampled, y_test, save,
                                                                                            result_file, epoch_num,
                                                                                            batch_size, lr, optimizer,
                                                                                            T, run_name)

    return new_acc, new_f1, new_pre, new_rec, new_mcc, new_auc, new_aupr


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':

    X_onto_train, X_onto_test_ = load_feature("onto")
    print(f"size is: {X_onto_train.shape}")
    X_onto_test = X_onto_test_.to(device)
    del X_onto_test_
    gc.collect()
    print("onto data have been loaded!")

    X_prot_train, X_prot_test_ = load_feature("prot")
    X_prot_test = X_prot_test_.to(device)
    del X_prot_test_
    gc.collect()
    print("prot data have been loaded!")
    X_esm_train, X_esm_test_ = load_feature("esm")
    X_esm_test = X_esm_test_.to(device)
    del X_esm_test_
    gc.collect()
    print("esm data have been loaded!")
    y_onto_train_, y_onto_test_ = load_feature("label")
    y_onto_test = y_onto_test_.to(device)
    del y_onto_test_
    gc.collect()
    y_onto_train = y_onto_train_.to(device)
    del y_onto_train_
    gc.collect()

    print("label data have been loaded!")

    print(f"train set shape：{y_onto_train.shape}")
    print(f"test set shape：{y_onto_test.shape}")

    # 参数grid
    param_grid = {
        'lr': [0.0001],
        'batch_size': [64],
        'optimizer': ['AdamW'],
        'kernel_size_onto': [5],
        'kernel_size_prot': [5],
        'kernel_size_esm': [5],
        'T': [5, 10],
        'dropout': [0.3],
        'filter': [10],
    }
    grid = ParameterGrid(param_grid)
    cnt_train = 0
    best_auc = 0.0
    best_params = None
    best_metrics = {}
    # best_writer = SummaryWriter('runs_new/best_hparams')

    for params in grid:
        seed = 323
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        cnt_train += 1
        print(f"{cnt_train} Training with params: {params}")
        logging.info(f"{cnt_train} Training with params: {params}")
        run_name = "_".join([f"{k}-{v}" for k, v in params.items()])

        if cnt_train > 1:
            del model
            gc.collect()
            if hasattr(torch.cuda, 'empty_cache'):
                torch.cuda.empty_cache()

        # model
        model = ourModel(kernel_size_onto=params['kernel_size_onto'], kernel_size_prot=params['kernel_size_prot'],
                         kernel_size_esm=params['kernel_size_esm'], dropout=params['dropout'], num_filters=params['filter']).to(device)
        # print(f"模型参数量：{count_parameters(model)}")
        # print(model)
        if cnt_train == 1:
            continue

        # param
        threshold, models_num, epoch_num, batch_size, lr, optimizer, T = 0.5, 17, 500, params['batch_size'], params[
            'lr'], params['optimizer'], params['T']
        path_dir = './saved_models'
        record_file = "record" + f"{cnt_train}" + ".csv"
        result_file = 'results.csv'
        if not os.path.exists(path_dir):
            os.makedirs(path_dir)
        print('Models save in ' + path_dir)

        # train
        acc, f1, pre, rec, mcc, auc, aupr = train_models(X_onto_train, y_onto_train, X_onto_test, y_onto_test,
                                                         X_prot_train, X_prot_test,
                                                         X_esm_train, X_esm_test, model, models_num, epoch_num,
                                                         batch_size, lr, path_dir, record_file, device, optimizer, T,
                                                         run_name)

        metric = {
            'hparam/acc': acc,
            'hparam/f1': f1,
            'hparam/pre': pre,
            'hparam/rec': rec,
            'hparam/mcc': mcc,
            'hparam/auc': auc,
            'hparam/aupr': aupr
        }

        res = '\t'.join([
            '\n=====FINAL====\n accuracy:%0.6f' % acc,
            'f-score:%0.6f' % f1,
            'precision:%0.6f' % pre,
            'recall:%0.6f' % rec,
            'mcc:%0.6f' % mcc,
            'auc:%0.6f' % auc,
            'aupr:%0.6f' % aupr,
        ])

        logging.info(res)

        if auc > best_auc:
            best_auc = auc
            best_params = params
            best_metrics = metric

    logging.info(f"Best auc: {best_auc}")
    logging.info(f"Best params: {best_params}")
    logging.info(f"Best metrics: {best_metrics}")

