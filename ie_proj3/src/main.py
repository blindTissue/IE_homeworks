#!/usr/bin/env python

# 2022 Dongji Gao
# 2022 Yiwen Shao

import os
import sys
import string
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torch.optim as optim
from torch import nn
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from dataset import AsrDataset
from model import LSTM_ASR
import matplotlib.pyplot as plt
import json

def create_char_to_idx():
    chars = string.ascii_lowercase
    char_to_idx = {char: idx for idx, char in enumerate(chars)}
    char_to_idx['<sil>'] = len(chars)
    char_to_idx['<blank>'] = len(chars) + 1
    return char_to_idx

def create_idx_to_char():
    chars = string.ascii_lowercase
    idx_to_char = {idx: char for idx, char in enumerate(chars)}
    idx_to_char[len(chars)] = '<sil>'
    idx_to_char[len(chars) + 1] = '<blank>'
    return idx_to_char


def get_possible_words(trnscr_path: str)-> list:
    out = []
    word_set = set()
    with open(trnscr_path, 'r') as f:
        next(f)  # Skip header
        for line in f:
            word = line.strip()
            if word in word_set:
                continue
            else:
                word_set.add(word)

            word = [l for l in word]
            word.insert(0, '<sil>')
            word.append('<sil>')
            out.append(word)
    return out

def all_word_to_tensor(words) -> list[torch.Tensor]:
    char_to_idx = create_char_to_idx()
    out = []
    for word in words:
        word_id = [char_to_idx[c] for c in word]
        out.append(torch.tensor(word_id))
    return out

def tensor_to_word(tensor: torch.tensor, idx_to_char: dict) -> str:
    out = []
    for char in tensor:
        char = char.item()
        out.append(idx_to_char[char])
    out = list(filter(lambda x: x != '<sil>', out))

    out = ''.join(out)
    return out


def collate_fn(batch):
    """
    Collate function for the dataloader.
    Pads sequences in the same batch to have equal length.

    Args:
        batch: List of (word_spelling, features) tuples

    Returns:
        padded_word_spellings: Padded word spellings
        padded_features: Padded features
        word_lengths: Original lengths of word spellings
        feature_lengths: Original lengths of features
    """
    features, word_spellings= zip(*batch)

    # Convert word spellings to indices
    char_to_idx = create_char_to_idx()
    word_indices = []
    for word in word_spellings:
        indices = [char_to_idx[char] for char in word]
        word_indices.append(torch.tensor(indices))


    padded_words = pad_sequence(word_indices, batch_first=True, padding_value=char_to_idx['<blank>'])

    padded_features = pad_sequence(features, batch_first=True) # Since CTCloss ignores items after length, can do this.

    word_lengths = torch.tensor([len(word) for word in word_spellings], dtype=torch.long)
    feature_lengths = torch.tensor([len(feat) for feat in features], dtype=torch.long)

    return padded_words, padded_features, word_lengths, feature_lengths



def train(train_dataloader, model, ctc_loss, optimizer):
    model.train()
    loss_add = 0

    for batch in train_dataloader:
        optimizer.zero_grad()
        gold_out, input_emb, gold_lengths, input_lengths = batch
        preds = model(input_emb)
        preds = preds.permute(1,0,2)

        
        loss = ctc_loss(log_probs=preds, targets=gold_out, input_lengths = input_lengths, target_lengths=gold_lengths)

        loss_add += loss.item()
        loss.backward()
        optimizer.step()
    return loss_add

def get_loss(val_dataloader, model, ctc_loss):
    model.eval()
    loss_add = 0
    with torch.no_grad():
        for batch in val_dataloader:
            gold_out, input_emb, gold_lengths, input_lengths = batch
            preds = model(input_emb)
            preds = preds.permute(1,0,2)
            loss = ctc_loss(log_probs=preds, targets=gold_out, input_lengths = input_lengths, target_lengths=gold_lengths)
            loss_add += loss.item()
    return loss_add



def decode(batch, model, ctc_loss, all_word_list):
    """
    Implemented the "complex method.
    :param batch: Batch of features
    :param model: Model to run
    :param ctc_loss: ctcloss. Need reduction=none to differentiate loss.
    :param all_word_list: list of all possible words.
    :return:
    """
    model.eval()
    with torch.no_grad():
        gold_out, input_emb, gold_lengths, input_lengths = batch
        batch_size = gold_out.shape[0]
        preds = model(input_emb)
        preds = preds.permute(1,0,2)
        loss_per_word = []

        # gets rid of blank characters for words only. this is to compare with all words.
        gold_out_list = list(gold_out)
        gold_lengths_list = list(gold_lengths)
        gold_out_words_only = [gold_out_list[i][:gold_lengths_list[i]] for i in range(batch_size)]

        gold_label_indices = []
        for g in gold_out_words_only:
            for i, w in enumerate(all_word_list):
                if torch.equal(w, g):
                    gold_label_indices.append(i)

        assert(len(gold_label_indices)== len(gold_out_words_only))


        for word_tensor in all_word_list:
            word_to_check = word_tensor.tile(batch_size, 1)
            word_length = torch.tensor([len(word_tensor)] * batch_size)

            loss = ctc_loss(log_probs=preds, targets=word_to_check,
                            input_lengths = input_lengths, target_lengths=word_length)
            loss = loss.detach()
            loss_per_word.append(loss)
        loss_per_word = torch.stack(loss_per_word) # creates a word X batch matrix

    loss_per_word_argmin = torch.argmin(loss_per_word, dim=0)
    most_probable_word = [ all_word_list[loss_per_word_argmin[i]] for i in range(len(loss_per_word_argmin))]
    #print(loss_per_word_argmin)
    correct_per_batch = sum([loss_per_word_argmin[i].item() == gold_label_indices[i] for i in range(batch_size)])
    loss_per_word_negative = -loss_per_word
    word_confidence = torch.softmax(loss_per_word_negative, dim=0)
    word_confidence = torch.max(word_confidence, 0)
    idx_to_char = create_idx_to_char()
    most_probable_word = [tensor_to_word(t, idx_to_char) for t in most_probable_word]
    return correct_per_batch, batch_size, word_confidence[0], most_probable_word


def compute_accuracy(dataloader, model, ctc_loss, all_word_list):
    total_correct = 0
    total_count = 0
    for batch in dataloader:
        correct, batch_size, word_confidence, most_probable_word = decode(batch, model, ctc_loss, all_word_list)
        print(most_probable_word)
        print(word_confidence)
        #assert(len(most_probable_word) == len(word_confidence))
        print(len(most_probable_word))
        print(len(word_confidence))
        total_correct += correct
        total_count += batch_size
    return total_correct / total_count

def plot_graph(train_loss: list, validation_loss: list, save_path: str):
    plt.plot(train_loss, label='train')
    plt.plot(validation_loss, label='validation')
    plt.legend()
    plt.ylabel('CTC loss')
    plt.xlabel('Epoch')
    plt.title("CTC Loss Graph for Train and Validation")
    plt.savefig(save_path)


# run for the basic
def vanila_run():
    training_set = AsrDataset("../data/clsp.trnscr", feature_type="quantized", feature_file="../data/clsp.trnlbls",
                              feature_label_file="../data/clsp.lblnames", dataset_type="all")

    training_set, dev_set = random_split(training_set, [int(len(training_set) * .8), len(training_set) - int(len(training_set) * .8)])

    train_dataloader = DataLoader(training_set, batch_size=64, shuffle=True, collate_fn=collate_fn)
    dev_dataloader = DataLoader(dev_set, batch_size=64, shuffle=True, collate_fn=collate_fn)

    model = LSTM_ASR()

    # your can simply import ctc_loss from torch.nn
    loss_function = torch.nn.CTCLoss(blank=27) #blank is index 27

    # optimizer is provided
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)


    possible_word_vectors = get_possible_words(trnscr_path="../data/clsp.trnscr")
    all_word_list = all_word_to_tensor(possible_word_vectors)


    train_loss_list = []
    validation_loss_list = []
    train_accuracy_list = []
    validation_accuracy_list = []
    # Training
    num_epochs = 1
    for epoch in tqdm(range(num_epochs)):
        loss_per_epoch = train(train_dataloader, model, loss_function, optimizer)
        val_loss_per_epoch = get_loss(dev_dataloader, model, loss_function)
        train_loss_list.append(loss_per_epoch / len(train_dataloader))
        validation_loss_list.append(val_loss_per_epoch / len(dev_dataloader))
        print("Epoch {}/{}".format(epoch + 1, num_epochs))
        print("Loss: {:.4f}".format(loss_per_epoch))
        print("Validation Loss: {:.4f}".format(val_loss_per_epoch))

        if epoch % 5 == 0:
            decode_loss_fn = nn.CTCLoss(blank=27, reduction='none')
            dev_accuracy = compute_accuracy(dev_dataloader, model, decode_loss_fn, all_word_list)
            train_accuracy = compute_accuracy(train_dataloader, model, decode_loss_fn, all_word_list)
            print("Accuray on train set: {:.4f}".format(train_accuracy))
            print("Accuracy on dev set: {:.4f}".format(dev_accuracy))
            train_accuracy_list.append(train_accuracy)
            validation_accuracy_list.append(dev_accuracy)

    train_val_accuracy = {
        "Train": train_accuracy_list,
        "Validation": validation_accuracy_list
    }
    with open("../results/train_val_acc1.json", "w") as f:
        json.dump(train_val_accuracy, f, indent=4)
    plot_graph(train_loss_list, validation_loss_list, "../results/train_val_loss1.png")

def contrastive_run():
    training_set = AsrDataset("../data/clsp.trnscr", feature_type="quantized", feature_file="../data/clsp.trnlbls",
                              feature_label_file="../data/clsp.lblnames", dataset_type="all")

    training_set, dev_set = random_split(training_set,
                                         [int(len(training_set) * .8), len(training_set) - int(len(training_set) * .8)])

    train_dataloader = DataLoader(training_set, batch_size=64, shuffle=True, collate_fn=collate_fn)
    dev_dataloader = DataLoader(dev_set, batch_size=64, shuffle=True, collate_fn=collate_fn)

    model = LSTM_ASR()

    # your can simply import ctc_loss from torch.nn
    loss_function = torch.nn.CTCLoss(blank=27)  # blank is index 27

    # optimizer is provided
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

    possible_word_vectors = get_possible_words(trnscr_path="../data/clsp.trnscr")
    all_word_list = all_word_to_tensor(possible_word_vectors)
    train_loss_list = []
    validation_loss_list = []
    max_epochs = 100
    pass

if __name__ == "__main__":
    vanila_run()



