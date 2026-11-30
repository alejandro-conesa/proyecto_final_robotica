import torch
import torch.nn as nn

class NeuralNetwork(nn.Module):
    '''
    Sustituye el ssistema de navegación Nav2 por una red neuronal
    que toma decisiones del movimiento a partir de lo que el robot percibe
    en ese instante

    Input:
        scan: apila los últimos 3 scans (B, 3, 360)
        goal: objetivo del robot (B, 3)
        vel: velocidad (B, 2)

    Output:
        u = (v, omega)
    '''
    def __init__(self):
        super().__init__()
        self.scan = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size = 5, stride = 2, padding = 2, padding_mode = 'circular'),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size = 5, stride = 2, padding = 2, padding_mode = 'circular'),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size = 3, stride = 2, padding = 1,  padding_mode = 'circular'),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2880, 128),
            nn.ReLU()
            )
        self.goal = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU()
        )
        self.vel = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU()
        )
        self.concat = nn.Sequential(
            nn.Linear(176, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Tanh()
        )

    def forward(self, scan, goal, vel):
        scan_x = self.scan(scan)
        goal_x = self.goal(goal)
        vel_x = self.vel(vel)
        conc1 = torch.cat((scan_x, goal_x), dim = 1)
        conc2 = torch.cat((conc1, vel_x), dim = 1)
        u = self.concat(conc2)
        return u
        
