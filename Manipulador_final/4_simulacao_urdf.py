import argparse
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

PASTA = Path(__file__).resolve().parent
URDF = PASTA / "manipulador_rrp.urdf"

def vetor(texto, padrao):
    if texto is None:
        return np.array(padrao, dtype=float)
    return np.array([float(v) for v in texto.split()], dtype=float)


def transformacao(xyz, rpy):
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])

    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = xyz
    return T


def ler_stl(caminho):
    dados = caminho.read_bytes()

    if len(dados) >= 84:
        n = struct.unpack_from("<I", dados, 80)[0]
        if 84 + 50*n == len(dados):
            vertices = np.empty((3*n, 3))
            faces = np.arange(3*n).reshape(-1, 3)
            for i in range(n):
                v = struct.unpack_from("<12fH", dados, 84 + 50*i)
                vertices[3*i:3*i+3] = np.array(v[3:12]).reshape(3, 3)
            return vertices, faces

    texto = dados.decode("utf-8", errors="ignore")
    vertices = []
    for linha in texto.splitlines():
        p = linha.strip().split()
        if p and p[0].lower() == "vertex":
            vertices.append([float(p[1]), float(p[2]), float(p[3])])

    if not vertices or len(vertices) % 3:
        raise ValueError(f"Arquivo STL invalido: {caminho}")

    vertices = np.asarray(vertices, dtype=float)
    return vertices, np.arange(len(vertices)).reshape(-1, 3)


def movimento_junta(tipo, eixo, valor):
    T = np.eye(4)
    if tipo == "fixed":
        return T

    eixo = eixo / np.linalg.norm(eixo)
    if tipo == "prismatic":
        T[:3, 3] = eixo * valor
    elif tipo in ("revolute", "continuous"):
        x, y, z = eixo
        K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        T[:3, :3] = np.eye(3) + np.sin(valor)*K + (1-np.cos(valor))*(K@K)
    else:
        raise ValueError(f"Tipo de junta nao suportado: {tipo}")
    return T


def carregar_modelo():
    root = ET.parse(URDF).getroot()
    links = {link.attrib['name']: link for link in root.findall('link')}
    juntas = {}
    for junta in root.findall('joint'):
        origem = junta.find('origin')
        eixo = junta.find('axis')
        limite = junta.find('limit')
        juntas[junta.attrib['name']] = {
            'parent': junta.find('parent').attrib['link'],
            'child': junta.find('child').attrib['link'],
            'type': junta.attrib['type'],
            'origin': transformacao(
                vetor(origem.get('xyz') if origem is not None else None, [0, 0, 0]),
                vetor(origem.get('rpy') if origem is not None else None, [0, 0, 0])),
            'axis': vetor(eixo.get('xyz') if eixo is not None else None, [1, 0, 0]),
            'limits': (float(limite.get('lower', '-inf')),
                       float(limite.get('upper', 'inf'))) if limite is not None
                      else (-np.inf, np.inf),
        }
    return links, juntas


def cinematica_direta(juntas, q):
    transformacoes = {'base_link': np.eye(4)}

    def montar(parent):
        for nome, junta in juntas.items():
            if junta['parent'] == parent:
                transformacoes[junta['child']] = (
                    transformacoes[parent] @ junta['origin']
                    @ movimento_junta(junta['type'], junta['axis'], q.get(nome, 0.0)))
                montar(junta['child'])

    montar('base_link')
    return transformacoes


def criar_trajetoria():
    pontos = np.array([
        [0, 1, 0.5], [1, 1, 0.5], [1, 1, 0.8], [0, 1, 0.8],
        [0, 1, 1.1], [1, 1, 1.1], [1, 1, 1.4], [0, 1, 1.4],
    ], dtype=float)
    tempo = np.arange(0, 12.0 + 0.02 / 2, 0.02)
    distancias = np.linalg.norm(np.diff(pontos, axis=0), axis=1)
    tempos_pontos = np.r_[0.0, np.cumsum(distancias)]
    tempos_pontos *= 12.0 / tempos_pontos[-1]
    trajetoria = np.column_stack([
        np.interp(tempo, tempos_pontos, pontos[:, eixo]) for eixo in range(3)
    ])
    return pontos, tempo, trajetoria


def calcular_juntas(juntas, trajetoria, respeitar_limites):
    # Solucao analitica para a cadeia RRP deste URDF: eixos Z, Y e X.
    # No URDF, rotacao positiva em Y aponta o braco para baixo.
    neutro = cinematica_direta(juntas, {})
    pivo = neutro[juntas['joint_2']['child']][:3, 3]
    comprimento = np.linalg.norm(neutro['end_effector'][:3, 3] - pivo)
    deslocamento = trajetoria - pivo
    x, y, z = deslocamento.T
    q = np.column_stack((
        np.arctan2(y, x),
        np.arctan2(-z, np.hypot(x, y)),
        np.linalg.norm(deslocamento, axis=1) - comprimento,
    ))
    for coluna, nome in enumerate(('joint_1', 'joint_2', 'joint_3')):
        inferior, superior = juntas[nome]['limits']
        fora = (q[:, coluna] < inferior - 1e-9) | (q[:, coluna] > superior + 1e-9)
        if fora.any():
            unidade = 'm' if juntas[nome]['type'] == 'prismatic' else 'rad'
            print(f'{nome}: solicitado [{q[:, coluna].min():.3f}, '
                  f'{q[:, coluna].max():.3f}] {unidade}; '
                  f'limites URDF [{inferior:.3f}, {superior:.3f}] {unidade}.')
            if not respeitar_limites:
                print('  Trajetoria exata: limites extrapolados nesta visualizacao.')
        if respeitar_limites:
            q[:, coluna] = np.clip(q[:, coluna], inferior, superior)
    return q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--respeitar-limites', action='store_true',
                        help='Limita as juntas ao URDF; o efetuador pode sair do zigue-zague.')
    args = parser.parse_args()
    links, juntas = carregar_modelo()
    pontos, tempo, trajetoria = criar_trajetoria()
    q_traj = calcular_juntas(juntas, trajetoria, args.respeitar_limites)
    nomes = ('joint_1', 'joint_2', 'joint_3')
    poses = [cinematica_direta(juntas, dict(zip(nomes, q))) for q in q_traj]
    caminho_real = np.array([pose['end_effector'][:3, 3] for pose in poses])
    erro = np.linalg.norm(caminho_real - trajetoria, axis=1)
    print(f'Erro cartesiano maximo: {erro.max():.6f} m')

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    malhas = []
    for nome, link in links.items():
        for visual in link.findall('visual'):
            mesh = visual.find('./geometry/mesh')
            if mesh is None:
                continue
            arquivo = mesh.attrib['filename']
            if arquivo.startswith('package://'):
                arquivo = arquivo.split('/', 3)[-1]
            vertices, faces = ler_stl(PASTA / arquivo)
            vertices *= vetor(mesh.get('scale'), [1, 1, 1])
            origem = visual.find('origin')
            T_visual = transformacao(
                vetor(origem.get('xyz') if origem is not None else None, [0, 0, 0]),
                vetor(origem.get('rpy') if origem is not None else None, [0, 0, 0]))
            vertices = np.column_stack((vertices, np.ones(len(vertices)))) @ T_visual.T
            material = visual.find('./material/color')
            cor = vetor(material.get('rgba') if material is not None else None,
                        [0.7, 0.7, 0.7, 1])
            mundo = vertices @ poses[0][nome].T
            colecao = Poly3DCollection(mundo[faces, :3], facecolors=[cor],
                                      edgecolors='none')
            ax.add_collection3d(colecao)
            malhas.append((nome, vertices, faces, colecao))

    # Inclui todas as poses nos limites para evitar cortes durante o movimento.
    limites = [trajetoria, caminho_real]
    for nome, vertices, _, _ in malhas:
        for pose in poses:
            mundo = (vertices @ pose[nome].T)[:, :3]
            limites.append(np.array([mundo.min(axis=0), mundo.max(axis=0)]))
    todos = np.vstack(limites)
    minimo, maximo = todos.min(axis=0), todos.max(axis=0)
    centro = (minimo + maximo) / 2
    raio = max((maximo - minimo).max() / 2, 0.1) * 1.12
    ax.set_xlim(centro[0] - raio, centro[0] + raio)
    ax.set_ylim(centro[1] - raio, centro[1] + raio)
    ax.set_zlim(centro[2] - raio, centro[2] + raio)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.view_init(elev=24, azim=40)
    modo = 'juntas limitadas ao URDF' if args.respeitar_limites else 'trajetoria exata; limites extrapolados'
    ax.set_title(f'Manipulador RRP - zigue-zague com URDF\n{modo}')
    ax.plot(*trajetoria.T, '--', color='gray', alpha=0.65, label='Trajetoria desejada')
    ax.scatter(*pontos.T, color='black', s=15, label='Pontos de referencia')
    rastro, = ax.plot([], [], [], color='red', linewidth=2, label='Efetuador (URDF)')
    ponta, = ax.plot([], [], [], 'o', color='red', markersize=5)
    texto = ax.text2D(0.02, 0.95, '', transform=ax.transAxes)
    ax.legend(loc='lower left')

    def atualizar(i):
        for nome, vertices, faces, colecao in malhas:
            mundo = vertices @ poses[i][nome].T
            colecao.set_verts(mundo[faces, :3])
        rastro.set_data_3d(*caminho_real[:i + 1].T)
        ponta.set_data_3d(*caminho_real[i:i + 1].T)
        texto.set_text(f't = {tempo[i]:.2f} s | erro = {erro[i]:.3f} m')
        return tuple(m[3] for m in malhas) + (rastro, ponta, texto)

    animacao = FuncAnimation(fig, atualizar, frames=len(tempo),
                             interval=20, blit=False, repeat=False)
    # Mantem a animacao viva enquanto a janela estiver aberta.
    fig._animacao = animacao
    plt.show()
    return fig, atualizar, caminho_real, q_traj


if __name__ == '__main__':
    main()
