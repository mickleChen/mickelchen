import collections
import re
from d2l import torch as d2l
import torch
import random
from torch.nn import functional as F
from torch import nn
import math
from common import *
import os

d2l.DATA_HUB['fra-eng'] = (d2l.DATA_URL + 'fra-eng.zip', '94646ad1522d915e7b0f9296181140edcf86a4f5')

def read_date_nmt():
    data_dir = d2l.download_extract('fra-eng')
    with open(os.path.join(data_dir, 'fra.txt'), 'r', encoding='utf-8') as f:
        return f.read()

def test1():
    data = read_date_nmt()
    print(data[:100])

def preprocess_nmt(text):
    def no_space(char, prev_char):
        return char in set('.,!?') and prev_char != ' '
    text = text.replace('\u202f', ' ').replace('\xa0', ' ').lower()
    out = [' ' + char if i > 0 and no_space(char, text[i-1]) else char
          for i, char in enumerate(text)]
    return ''.join(out)

def tokenize_nmt(text, num_examples = None):
    source, target = [], []
    for i, line in enumerate(text.split('\n')):
        if num_examples and i > num_examples:
            break
        parts = line.split('\t')
        if len(parts) == 2:
            source.append(parts[0].split(' '))
            target.append(parts[1].split(' '))
    return source, target   

def show_list_len_pair_hist(legend, xlabel, ylabel, xlist, ylist):
    d2l.plt.figure() 
    d2l.set_figsize()
    _, _, patches = d2l.plt.hist([[len(x) for x in xlist], [len(y) for y in ylist]])
    d2l.plt.xlabel(xlabel)
    d2l.plt.ylabel(ylabel)
    for patch in patches[1].patches:
        patch.set_hatch('/')
    d2l.plt.legend(legend)
    d2l.plt.show()

def test2():
    data = read_date_nmt()
    text = preprocess_nmt(data)
    source, target = tokenize_nmt(text)
    show_list_len_pair_hist(['source', 'target'], 'token length', 'count', source, target)

def truncate_pad(line, num_steps, padding_token):
    if len(line) > num_steps:
        return line[:num_steps]
    else:
        return line + [padding_token] * (num_steps - len(line))

def build_array_mnt(lines, vocab, num_steps):
    lines = [vocab[line] for line in lines]
    lines = [l + [vocab['<eos>']] for l in lines]
    array = torch.tensor([truncate_pad(line, num_steps, vocab['<pad>']) for line in lines])
    valid_len = (array != vocab['<pad>']).type(torch.int32).sum(dim=1)
    return array, valid_len
    
def load_data_nmt(batch_size, num_steps, num_examples = 600):
    text = preprocess_nmt(read_date_nmt())
    source, target = tokenize_nmt(text, num_examples)
    src_vocab = d2l.Vocab(source, min_freq=2, reserved_tokens=['<pad>', '<eos>', '<eos>'])
    tgt_vocab = d2l.Vocab(target, min_freq=2, reserved_tokens=['<pad>', '<eos>', '<eos>'])   
    src_array, src_valid_len = build_array_mnt(source, src_vocab, num_steps)
    tgt_array, tgt_valid_len = build_array_mnt(target, tgt_vocab, num_steps)
    data_arrays = (src_array, src_valid_len, tgt_array, tgt_valid_len)
    data_iter = d2l.load_array(data_arrays, batch_size)
    return data_iter, src_vocab, tgt_vocab

def test3():
    data = read_date_nmt()
    text = preprocess_nmt(data)
    source, target = tokenize_nmt(text)
    src_vocab = d2l.Vocab(source, min_freq=2, reserved_tokens=['<pad>', '<eos>', '<eos>'])
    truncate_pad(src_vocab[source[0]], 10, src_vocab['<pad>'])
    # print(len(src_vocab))
    
def test4():
    data_iter, src_vocab, tgt_vocab = load_data_nmt(2, 8)
    for X, X_valid_len, Y, Y_valid_len in data_iter:
        print('X:', X.type(torch.int32))
        print('X_valid_len:', X_valid_len)
        print('Y:', Y.type(torch.int32))
        print('Y_valid_len:', Y_valid_len)
        break

class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder, **kwargs):
        super(EncoderDecoder, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, enc_X, dec_X, *kwargs):
        enc_outputs = self.encoder(enc_X, *kwargs)
        dec_state = self.decoder.init_state(enc_outputs, *kwargs)
        return self.decoder(dec_X, dec_state)

if __name__ == '__main__':
    # test1()
    # test2()
    # test3()
    test4()
