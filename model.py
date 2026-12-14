import pennylane as qml
import torch
from torch import nn


def circuit(
    z, t, topology="ring", encoding="Y", noise=0.0, readout=0.0, rotate_basis=False
):
    def error(i, p, duration):
        if noise:
            qml.DepolarizingChannel(p * noise, wires=i)
            qml.ThermalRelaxationError(0.0, 50000.0, 70000.0, duration * noise, wires=i)

    for i in range(4):
        (qml.RY if encoding == "Y" else qml.RX)(z[..., i], wires=i)
        error(i, 0.001, 30)
    for layer in t:
        for i in range(4):
            qml.RY(layer[i, 0], wires=i)
            error(i, 0.001, 30)
            qml.RZ(layer[i, 1], wires=i)
            error(i, 0.001, 30)
        for i in range({"ring": 4, "linear": 3, "none": 0}[topology]):
            j = (i + 1) % 4
            qml.CNOT(wires=[i, j])
            for wire in (i, j):
                error(wire, 0.01, 300)
    # Optional ablation only. A fixed rotation makes the last phase observable.
    if rotate_basis:
        for i in range(4):
            qml.RY(torch.pi / 4, wires=i)
            error(i, 0.001, 30)
    if readout:
        for i in range(4):
            qml.BitFlip(readout, wires=i)
    return qml.probs(wires=range(4))


exact = qml.QNode(
    circuit,
    qml.device("default.qubit", wires=4),
    interface="torch",
    diff_method="backprop",
)
mixed = qml.QNode(
    circuit, qml.device("default.mixed", wires=4), interface="torch", diff_method=None
)


class Modulator(nn.Module):
    def __init__(
        self,
        kind,
        k,
        c=2048,
        branch="both",
        topology="ring",
        encoding="Y",
        init=0.0,
        rotate_basis=False,
    ):
        super().__init__()
        self.kind, self.branch, self.topology, self.encoding = (
            kind,
            branch,
            topology,
            encoding,
        )
        self.rotate_basis = rotate_basis
        self.head = nn.Sequential(nn.LayerNorm(c), nn.Dropout(0.25), nn.Linear(c, k))
        if kind == "plain":
            return
        self.project = nn.Sequential(
            nn.LayerNorm(2 * c),
            nn.Linear(2 * c, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 4),
            nn.Sigmoid(),
        )
        self.channel = nn.Sequential(
            nn.Linear(4, c // 4), nn.SiLU(), nn.Linear(c // 4, c), nn.Tanh()
        )
        self.spatial = nn.Sequential(nn.Conv2d(6, 1, 3, padding=1), nn.Tanh())
        self.alpha = nn.Parameter(torch.full((2,), init))
        if kind == "quantum":
            self.theta = nn.Parameter(0.1 * torch.randn(2, 4, 2))
            self.register_buffer(
                "sign",
                1.0 - 2 * ((torch.arange(16)[:, None] >> torch.arange(3, -1, -1)) % 2),
            )
        elif kind == "classical":
            self.mlp = nn.Sequential(
                nn.Linear(4, 2, bias=False),
                nn.SiLU(),
                nn.Linear(2, 4, bias=False),
                nn.Tanh(),
            )
        elif kind == "mps":
            self.cores = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(a, 2, b) * 0.6)
                    for a, b in [(1, 2), (2, 2), (2, 2), (2, 4)]
                ]
            )
        else:
            raise ValueError(kind)

    def angles(self, f):
        return torch.pi * self.project(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))

    def forward(self, f, shots=0, override=None):
        if self.kind == "plain":
            return self.head(f.mean((2, 3)))
        z = self.angles(f)
        if override is not None:
            e = override
        elif self.kind == "quantum":
            p = exact(
                z,
                self.theta,
                self.topology,
                self.encoding,
                rotate_basis=self.rotate_basis,
            ).float()
            e = (
                self.sign[torch.multinomial(p, shots, True)].mean(1)
                if shots
                else p @ self.sign
            )
        elif self.kind == "classical":
            e = self.mlp(z)
        else:
            v = z.new_ones(len(z), 1)
            for x, core in zip((z / 2).T, self.cores):
                v = torch.einsum(
                    "bi,bj,ijk->bk", v, torch.stack([x.cos(), x.sin()], 1), core
                )
            e = v.tanh()
        wc = self.channel(e)[:, :, None, None]
        ms = self.spatial(
            torch.cat(
                [
                    e[:, :, None, None].expand(-1, -1, *f.shape[2:]),
                    f.mean(1, True),
                    f.amax(1, True),
                ],
                1,
            )
        )
        scale = (
            1
            + self.alpha[0] * wc * (self.branch != "spatial")
            + self.alpha[1] * ms * (self.branch != "channel")
        )
        return self.head((f * scale).mean((2, 3)))
