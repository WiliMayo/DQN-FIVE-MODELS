from __future__ import division
import logging
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
from torch.utils.data import DataLoader


class Trainer(object):
    def  __init__(self, model, memory, device, batch_size, optimizer='sgd', weight_decay=0, lr_step_size=0, lr_gamma=1,
                  max_grad_norm=0):
        """
        Train the trainable model of a policy

        :param optimizer: 'sgd' (momentum 0.9) or 'adamw'
        :param lr_step_size: multiply the learning rate by lr_gamma every this many RL episodes (0 = never)
        :param max_grad_norm: clip the gradient to this norm (0 = no clipping)
        """
        self.model = model
        self.device = device
        self.criterion = nn.MSELoss().to(device)  # mean square error loss
        self.memory = memory
        self.data_loader = None
        self.batch_size = batch_size
        self.optimizer = None
        self.scheduler = None
        self.optimizer_name = optimizer
        self.weight_decay = weight_decay
        self.lr_step_size = lr_step_size
        self.lr_gamma = lr_gamma
        self.max_grad_norm = max_grad_norm

    def set_learning_rate(self, learning_rate):
        logging.info('Current learning rate: %f', learning_rate)
        if self.optimizer_name == 'sgd':
            self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9,
                                       weight_decay=self.weight_decay)
        elif self.optimizer_name == 'adamw':
            self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=self.weight_decay)
        else:
            raise ValueError('Unknown optimizer: {}'.format(self.optimizer_name))
        if self.lr_step_size > 0:
            self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, self.lr_step_size, self.lr_gamma)

    def clip_gradient(self):
        if self.max_grad_norm > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

    def optimize_epoch(self, num_epochs):
        #print('MEMORY')
        #print(len(self.memory.memory))
        if self.optimizer is None:
            raise ValueError('Learning rate is not set!')
        if self.data_loader is None:

            # randomly sample a batch of data from memory
            self.data_loader = DataLoader(self.memory, self.batch_size, shuffle=True)

        average_epoch_loss = 0
        for epoch in range(num_epochs):
            epoch_loss = 0
            for data in self.data_loader:     # until all the dataset is read
                inputs, values = data
                inputs = Variable(inputs)     # inputs: state: batchsize * human_num * (6+7)
                values = Variable(values)     # value of the state

                self.optimizer.zero_grad()    # clear the gradients
                outputs = self.model(inputs)  # forward function in SARL: input state, output value
                loss = self.criterion(outputs, values)
                loss.backward()
                self.clip_gradient()
                self.optimizer.step()
                epoch_loss += loss.data.item()
            
            #print(epoch_loss)

            average_epoch_loss = epoch_loss / len(self.memory)
            logging.debug('Average loss in epoch %d: %.2E', epoch, average_epoch_loss)

        return average_epoch_loss

    def optimize_batch(self, num_batches):
        if self.optimizer is None:
            raise ValueError('Learning rate is not set!')
        if self.data_loader is None:
            self.data_loader = DataLoader(self.memory, self.batch_size, shuffle=True)
        losses = 0
        for _ in range(num_batches):
            inputs, values = next(iter(self.data_loader))
            inputs = Variable(inputs)
            values = Variable(values)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, values)
            loss.backward()
            self.clip_gradient()
            self.optimizer.step()
            losses += loss.data.item()

        if self.scheduler is not None:
            self.scheduler.step()

        average_loss = losses / num_batches
        logging.debug('Average loss : %.2E', average_loss)

        return average_loss
