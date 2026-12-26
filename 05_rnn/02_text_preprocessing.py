#--coding:utf-8--
# 文本预处理

import torch
import re
import collections

def read_time_machine():
    with open("data/timemachine.txt", "r") as f:
        lines = f.readlines()
    output = list()
    for line in lines:
        line = re.sub('[^A-Za-z]+', ' ', line).lower()
        output.append(line)
    return output

def tokenize(lines, token='word'):
    if token == 'word':
        return [line.split() for line in lines]
    elif token == 'char':
        return [line.split() for line in lines]
    return list()

def count_corpus(tokens):
    ''' 统计token的频率 '''
    if len(tokens) == 0 or isinstance(tokens[0], list):
        tokens = [token for line in tokens for token in line]
    return collections.Counter(tokens)

class Vocab:
    ''' 词汇表 '''
    def __init__(self, tokens=None, min_freq=0, reserved_tokens=None):
        if tokens is None:
            tokens = []
        if reserved_tokens is None:
            reserved_tokens = []
        counter = count_corpus(tokens)
        self.token_freqs = sorted(counter.items(),
                                  key=lambda x:x[1],
                                  reverse=True)
        self.unk, uniq_tokens = 0, ['<unk>'] + reserved_tokens
        for token, freq in self.token_freqs:
            if freq >= min_freq and token not in uniq_tokens:
                uniq_tokens.append(token)
        self.idx_to_token, self.token_to_idx = [], dict()
        for token in uniq_tokens:
            self.idx_to_token.append(token)
            self.token_to_idx[token] = len(self.idx_to_token)

    def __len__(self):
        return len(self.idx_to_token)

    def __getitem__(self, tokens):
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.unk)
        return [self.__getitem__(token) for token in tokens]

    def to_tokens(self, indices):
        if not isinstance(indices, (list, tuple)):
            return self.idx_to_token[indices]
        return [self.idx_to_token[index] for index in indices]

def load_corpus_time_machine(max_tokens=-1):
    ''' 返回时光机器数据集的标记索引列表和词汇表 '''
    lines = read_time_machine()
    tokens = tokenize(lines, 'char')
    vocab = Vocab(tokens)
    corpus = [vocab[token] for line in tokens for token in line]
    if max_tokens > 0:
        corpus = corpus[:max_tokens]
    return corpus, vocab

if __name__ == "__main__":
    lines = read_time_machine()
    print(len(lines), lines[0])

    tokens = tokenize(lines)
    for i in range(11):
        print(tokens[i])

    vocab = Vocab(tokens)
    print(list(vocab.token_to_idx.items())[:10])

    for i in [0, 10]:
        print('words:', tokens[i])
        print('indices:', vocab[tokens[i]])
    print('\n')

    corpus, vocab = load_corpus_time_machine()
    print(len(corpus), len(vocab))

