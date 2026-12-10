import torch
import torch.nn as nn


class NeuralNetwork(nn.Module):
    '''
    Sustituye el sistema de navegación Nav2 por una red neuronal
    que toma decisiones del movimiento a partir de lo que el robot percibe
    en ese instante

    Input:
        scan: apila los últimos 3 scans (B, 3, n_beams), rangos / range_max
        goal: objetivo en el marco del robot (B, 3): dx, dy, error de orientación
        vel: velocidad actual normalizada (B, 2); se ignora con use_vel=False

    Output:
        u = (v, omega) normalizados a [-1, 1] (multiplicar por v_max, w_max de stats.json)
    '''
    def __init__(self, n_beams=640, n_stack=3, use_vel=True):
        super().__init__()
        # Sin la velocidad actual la red no puede limitarse a repetirla (problema "copycat"
        # de la imitación): tiene que decidir con el scan y el destino.
        self.use_vel = use_vel
        self.scan = nn.Sequential(
            nn.Conv1d(n_stack, 32, kernel_size=5, stride=2, padding=2, padding_mode='circular'),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, padding_mode='circular'),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1, padding_mode='circular'),
            nn.ReLU(),
            nn.Flatten(),
        )
        # Tamaño tras las convoluciones (2880 con 360 rayos, 5120 con los 640 del lidar).
        with torch.no_grad():
            flat = self.scan(torch.zeros(1, n_stack, n_beams)).shape[1]
        self.scan.append(nn.Linear(flat, 128))
        self.scan.append(nn.ReLU())
        self.goal = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU()
        )
        self.vel = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU()
        )
        self.concat = nn.Sequential(
            nn.Linear(128 + 32 + (16 if use_vel else 0), 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Tanh()
        )

    def forward(self, scan, goal, vel):
        scan_x = self.scan(scan)
        goal_x = self.goal(goal)
        if not self.use_vel:
            return self.concat(torch.cat((scan_x, goal_x), dim=1))
        vel_x = self.vel(vel)
        return self.concat(torch.cat((scan_x, goal_x, vel_x), dim=1))
