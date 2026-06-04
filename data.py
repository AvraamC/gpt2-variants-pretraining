import numpy as np
import torch


class DataLoaderLite:
    #Take (B, T) batches from a flat uint16 token file (+wrap around if reaches the end)

    def __init__(self, data_path, B, T):
        self.B = B
        self.T = T
        self.data_path = data_path
        self.tokens = np.memmap(data_path, dtype=np.uint16, mode='r') #use memmap to keep large files on disk vs in RAM
        self.ntokens = len(self.tokens)
        assert self.ntokens > B * T + 1, \
            f"{data_path} has only {self.ntokens} tokens, need > {B * T + 1}" #check that number of tokens larger than batch*seq length
        print(f"loaded {self.ntokens:,} tokens from {data_path} "
              f"({self.ntokens // (B * T)} batches / epoch)")
        self.current_position = 0

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position:self.current_position + B * T + 1]

        buf = torch.from_numpy(buf.astype(np.int64))
        x = buf[:-1].view(B, T) #Shift both by one to create targets for every input position
        y = buf[1:].view(B, T)
        self.current_position += B * T
        
        if self.current_position + (B * T + 1) > self.ntokens: #wrap around if the next batch would run past the end
            self.current_position = 0
        return x, y

    def state_dict(self):
        return {'current_position': self.current_position}

    def load_state_dict(self, state):
        self.current_position = state['current_position']
