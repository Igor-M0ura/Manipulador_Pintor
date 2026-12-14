import argparse
import csv
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import roboticstoolbox as rtb
from roboticstoolbox.backends.PyPlot import PyPlot
from roboticstoolbox.models.URDF.URDFRobot import URDF_read

PASTA = Path(__file__).resolve().parent
URDF = PASTA / 'manipulador_rrp.urdf'
NOMES = ('joint_1', 'joint_2', 'joint_3')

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


def poses_juntas(juntas, q):
    # CD implementada por produto de transformacoes homogeneas do URDF
    return cinematica_direta(juntas, dict(zip(NOMES, q)))


def validar_q(juntas, q, extrapolar=False):
    q = np.asarray(q, dtype=float)
    if q.shape != (3,) or not np.isfinite(q).all():
        raise ValueError('Informe tres valores finitos: theta1 theta2 d3.')
    for i, nome in enumerate(NOMES):
        inferior, superior = juntas[nome]['limits']
        if not extrapolar and not inferior - 1e-9 <= q[i] <= superior + 1e-9:
            raise ValueError(f'{nome} = {q[i]:.6f} fora de [{inferior}, {superior}]. '
                             'Escolha outro alvo; --extrapolar permite apenas a demonstracao matematica.')
    return q


def cinematica_inversa(juntas, xyz, extrapolar=False, referencia=None):
    """
    CI analitica propria para ESTE URDF RRP (eixos Z, Y, X).

    x = (L+d) cos(theta2) cos(theta1)
    y = (L+d) cos(theta2) sin(theta1)
    z = h - (L+d) sin(theta2)
    Usa o ramo de raio positivo e theta2 em [-pi/2, pi/2].
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError('Informe tres coordenadas cartesianas finitas.')
    neutro = poses_juntas(juntas, np.zeros(3))
    pivo = neutro['link_2'][:3, 3]
    comprimento = np.linalg.norm(neutro['end_effector'][:3, 3] - pivo)
    x, y, z = xyz - pivo
    raio = np.hypot(x, y)
    theta1 = (referencia[0] if referencia is not None else 0.0) if raio < 1e-10 else np.arctan2(y, x)
    q = np.array([theta1, np.arctan2(-z, raio), np.linalg.norm(xyz - pivo) - comprimento])
    validar_q(juntas, q, extrapolar)
    if not np.allclose(poses_juntas(juntas, q)['end_effector'][:3, 3], xyz, atol=1e-9):
        raise ValueError('Alvo nao resolvido pela cinematica inversa deste modelo.')
    return q


def carregar_inerciais(links, juntas):
    corpos = []
    pais = {j['child']: (nome, j['parent']) for nome, j in juntas.items()}
    for nome, link in links.items():
        inertial = link.find('inertial')
        if inertial is None:
            continue
        origem = inertial.find('origin')
        T = transformacao(
            vetor(origem.get('xyz') if origem is not None else None, [0, 0, 0]),
            vetor(origem.get('rpy') if origem is not None else None, [0, 0, 0]))
        valores = inertial.find('inertia').attrib
        xx, yy, zz, xy, xz, yz = (float(valores[k]) for k in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz'))
        I = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        ancestrais = []
        atual = nome
        while atual in pais:
            junta, atual = pais[atual]
            if junta in NOMES:
                ancestrais.append(NOMES.index(junta))
        corpos.append((nome, float(inertial.find('mass').get('value')), T, I, ancestrais))
    return corpos


def massa_gravidade(juntas, corpos, q):
    # M = soma(m Jv.T Jv + Jw.T R I R.T Jw); G = dU/dq.

    poses = poses_juntas(juntas, q)
    eixos, origens = [], []
    for nome in NOMES:
        junta = juntas[nome]
        antes = poses[junta['parent']] @ junta['origin']
        eixos.append(antes[:3, :3] @ (junta['axis'] / np.linalg.norm(junta['axis'])))
        origens.append(antes[:3, 3])
    M, G = np.zeros((3, 3)), np.zeros(3)
    for nome, massa, T_com, I_com, ancestrais in corpos:
        T = poses[nome] @ T_com
        Jv, Jw = np.zeros((3, 3)), np.zeros((3, 3))
        for i in ancestrais:
            if juntas[NOMES[i]]['type'] == 'prismatic':
                Jv[:, i] = eixos[i]
            else:
                Jv[:, i] = np.cross(eixos[i], T[:3, 3] - origens[i])
                Jw[:, i] = eixos[i]
        I_mundo = T[:3, :3] @ I_com @ T[:3, :3].T
        M += massa * Jv.T @ Jv + Jw.T @ I_mundo @ Jw
        G += massa * 9.81 * Jv[2, :]
    return M, G


def calcular_esforcos(juntas, corpos, q, qd, qdd, atrito):
    # Lagrange: tau = M qdd + C(q,qd) qd + G + B qd + Fc sign(qd).

    M, G = massa_gravidade(juntas, corpos, q)
    derivadas = np.empty((3, 3, 3))  # [indice derivado, linha, coluna]
    for k in range(3):
        passo = np.zeros(3)
        passo[k] = 1e-5
        mais, _ = massa_gravidade(juntas, corpos, q + passo)
        menos, _ = massa_gravidade(juntas, corpos, q - passo)
        derivadas[k] = (mais - menos) / (2e-5)
    coriolis = np.zeros(3)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                gamma = (derivadas[k, i, j] + derivadas[j, i, k] - derivadas[i, j, k]) / 2
                coriolis[i] += gamma * qd[j] * qd[k]
    return M @ qdd + coriolis + G + atrito[:, 0] * qd + atrito[:, 1] * np.sign(qd)


def criar_movimento(juntas, args):
    # Interpolacao de quinto grau propria, no espaco cartesiano para a trajetoria. 
    # s(u)=10u^3-15u^4+6u^5
 
    tempo = np.linspace(0, 12, 601)
    if args.direta is not None or args.inversa is not None:
        destino = (validar_q(juntas, args.direta, args.extrapolar) if args.direta is not None
                   else cinematica_inversa(juntas, args.inversa, args.extrapolar))
        u = tempo / tempo[-1]
        s = 10*u**3 - 15*u**4 + 6*u**5
        q = s[:, None] * destino
        real = np.array([poses_juntas(juntas, qi)['end_effector'][:3, 3] for qi in q])
        print('Posicao final XYZ (m):', real[-1])
        print('Juntas finais [rad, rad, m]:', destino)
        return tempo, real, q, real[[0, -1]], 'Comando de cinematica direta' if args.direta is not None else 'Comando de cinematica inversa'
    if args.original:
        pontos = np.array([[0, 1, .5], [1, 1, .5], [1, 1, .8], [0, 1, .8],
                           [0, 1, 1.1], [1, 1, 1.1], [1, 1, 1.4], [0, 1, 1.4]])
    else:
        # Plano de trabalho y=1 m, varredura em X e Z, dentro do curso de 15 cm.
        pontos = np.array([[0, 1, .85], [.3, 1, .85], [.3, 1, .95], [0, 1, .95],
                           [0, 1, 1.05], [.3, 1, 1.05], [.3, 1, 1.15], [0, 1, 1.15]])
    bordas = np.linspace(0, tempo[-1], len(pontos))
    k = np.clip(np.searchsorted(bordas, tempo, side='right') - 1, 0, len(pontos) - 2)
    u = (tempo - bordas[k]) / (bordas[k + 1] - bordas[k])
    s = 10*u**3 - 15*u**4 + 6*u**5
    desejado = pontos[k] + s[:, None] * (pontos[k + 1] - pontos[k])
    q = np.array([cinematica_inversa(juntas, xyz, args.extrapolar) for xyz in desejado])
    return tempo, desejado, q, pontos, 'Zigue-zague cartesiano (parada nos vertices)'


class CenaURDF:
    """
    Malhas do codigo 4 dentro do backend PyPlot da Robotics Toolbox.

    env.add registra o Robot URDF real. O desenho padrao (que chama fkine_all)
    fica desativado; seu callback draw e substituido pela nossa CD e malhas.
    env.step executa a simulacao e chama esse desenho em cada amostra.
    """
    def __init__(self, links, juntas, q, caminho, pontos, titulo):
        elinks, nome, *_ = URDF_read(str(URDF))
        self.robot = rtb.Robot(elinks, name=nome)
        self.robot.control_mode = 'p'
        self.robot.q = q
        self.juntas = juntas
        self.env = PyPlot()
        referencias = np.vstack((caminho, [0, 0, 0], [0, 0, 1]))
        inferior = referencias.min(axis=0) - .35
        superior = referencias.max(axis=0) + .35
        limites = np.column_stack((inferior, superior)).ravel()
        self.env.launch(name=titulo, limits=limites)
        self.ax = self.env.ax
        self.ax.view_init(elev=24, azim=40)
        self.ax.set_title(titulo)
        self.ax.plot(*caminho.T, '--', color='gray', label='Trajetoria desejada')
        self.ax.scatter(*pontos.T, c='black', s=15, label='Pontos de referencia')
        self.rastro, = self.ax.plot([], [], [], 'r-', label='Efetuador (CD propria)')
        self.ponta, = self.ax.plot([], [], [], 'ro', markersize=5)
        self.ax.legend(loc='lower left')
        self.percorrido = []
        self.malhas = []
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
                T = transformacao(
                    vetor(origem.get('xyz') if origem is not None else None, [0, 0, 0]),
                    vetor(origem.get('rpy') if origem is not None else None, [0, 0, 0]))
                vertices = np.column_stack((vertices, np.ones(len(vertices)))) @ T.T
                material = visual.find('./material/color')
                cor = vetor(material.get('rgba') if material is not None else None, [.7, .7, .7, 1])
                colecao = Poly3DCollection([], facecolors=[cor], edgecolors='none')
                self.ax.add_collection3d(colecao)
                self.malhas.append((nome, vertices, faces, colecao))
        self.handle = self.env.add(self.robot, display=False, readonly=True)
        self.handle.draw = self.desenhar
        self.desenhar()

    def desenhar(self):
        poses = poses_juntas(self.juntas, self.robot.q)
        for nome, vertices, faces, colecao in self.malhas:
            mundo = vertices @ poses[nome].T
            colecao.set_verts(mundo[faces, :3])
        p = poses['end_effector'][:3, 3]
        self.percorrido.append(p.copy())
        self.rastro.set_data_3d(*np.array(self.percorrido).T)
        self.ponta.set_data_3d(*p.reshape(1, 3).T)


def plotar_graficos(tempo, q, qd, qdd, esforcos):
    unidades = [
        ['rad', 'rad', 'm'],
        ['rad/s', 'rad/s', 'm/s'],
        ['rad/s²', 'rad/s²', 'm/s²'],
        ['N.m', 'N.m', 'N']
    ]
    titulos = ['Posicao', 'Velocidade', 'Aceleracao', 'Torque / Forca']
    dados = (q, qd, qdd, esforcos)
    figuras = []

    # Uma figura independente para cada junta.
    for coluna in range(3):
        fig, axs = plt.subplots(4, 1, figsize=(9, 10), sharex=True)

        for linha, conjunto in enumerate(dados):
            ax = axs[linha]
            ax.plot(tempo, conjunto[:, coluna], lw=1.5)
            ax.set_title(titulos[linha])
            ax.set_ylabel(unidades[linha][coluna])
            ax.grid(alpha=.35)

            if linha == 3:
                ax.set_xlabel('Tempo (s)')

        fig.suptitle(
            f'Movimento do URDF - Junta {coluna + 1} - dinamica por Lagrange'
        )
        fig.tight_layout(rect=[0, 0, 1, .96])
        figuras.append(fig)

    return figuras


def reproduzir(cena, tempo, q, real, velocidade=2.0, fps=25.0):
    # Relogio real controla a reproducao; amostras de calculo sao preservadas.

    inicio = perf_counter()
    anterior = -1
    while plt.fignum_exists(cena.env.fig.number):
        inicio_quadro = perf_counter()
        instante = min((inicio_quadro - inicio) * velocidade, tempo[-1])
        i = int(np.clip(np.searchsorted(tempo, instante, side='right') - 1,
                        0, len(tempo) - 1))
        if i != anterior:
            cena.robot.q = q[i]
            cena.percorrido = list(real[:i])
            cena.env.sim_time = tempo[i]
            # env.step atualiza as malhas; sua pausa minima nao define o tempo fisico.
            cena.env.step(.001)
            anterior = i
        if i == len(tempo) - 1:
            break
        espera = 1 / fps - (perf_counter() - inicio_quadro)
        if espera > 0:
            plt.pause(espera)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument('--direta', type=float, nargs=3, metavar=('THETA1', 'THETA2', 'D3'))
    modo.add_argument('--inversa', type=float, nargs=3, metavar=('X', 'Y', 'Z'))
    modo.add_argument('--original', action='store_true', help='Zigue-zague grande dos codigos 1 e 4.')
    parser.add_argument('--extrapolar', action='store_true', help='Permite ultrapassar os limites apenas na demonstracao.')
    parser.add_argument('--sem-janelas', action='store_true', help='Exporta graficos/CSV sem abrir a simulacao.')
    parser.add_argument('--saida', type=Path, default=PASTA / 'resultados_codigo5')
    parser.add_argument('--velocidade', type=float, default=2.0,
                        help='Velocidade de reproducao visual (padrao: 2x); nao altera os graficos.')
    parser.add_argument('--fps', type=float, default=25.0,
                        help='Limite de quadros por segundo da visualizacao (padrao: 25).')
    args = parser.parse_args(argv)
    if not np.isfinite(args.velocidade) or args.velocidade <= 0:
        parser.error('--velocidade deve ser um numero positivo e finito.')
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error('--fps deve ser um numero positivo e finito.')
    links, juntas = carregar_modelo()
    if args.extrapolar:
        print('DEMONSTRACAO: limites de posicao podem ser extrapolados; nao e movimento fisicamente validado.')
    try:
        tempo, desejado, q, pontos, titulo = criar_movimento(juntas, args)
    except ValueError as exc:
        parser.error(str(exc))
    qd = np.gradient(q, tempo, axis=0, edge_order=2)
    # Evita que ruido de arredondamento acione atrito de Coulomb em repouso.
    qd[np.abs(qd) < 1e-10] = 0
    qdd = np.gradient(qd, tempo, axis=0, edge_order=2)
    # Todos os segmentos quinticos comecam/terminam em repouso.
    qd[[0, -1]] = 0
    qdd[[0, -1]] = 0
    corpos = carregar_inerciais(links, juntas)
    root = ET.parse(URDF).getroot()
    atrito, limites_vel, limites_esforco = [], [], []
    for nome in NOMES:
        xml = root.find(f"joint[@name='{nome}']")
        dyn, limite = xml.find('dynamics'), xml.find('limit')
        atrito.append([float(dyn.get('damping', 0)), float(dyn.get('friction', 0))]
                     if dyn is not None else [0, 0])
        limites_vel.append(float(limite.get('velocity', 'inf')))
        limites_esforco.append(float(limite.get('effort', 'inf')))
    print('Calculando dinamica com massas, COM e inercia do URDF...', flush=True)
    esforcos = np.array([calcular_esforcos(juntas, corpos, qi, vi, ai, np.array(atrito))
                        for qi, vi, ai in zip(q, qd, qdd)])
    real = np.array([poses_juntas(juntas, qi)['end_effector'][:3, 3] for qi in q])
    print(f'Erro cartesiano maximo: {np.linalg.norm(real - desejado, axis=1).max():.3e} m')
    for i, nome in enumerate(NOMES):
        velocidade, esforco = np.max(np.abs(qd[:, i])), np.max(np.abs(esforcos[:, i]))
        print(f'{nome}: posicao [{q[:, i].min():.4f}, {q[:, i].max():.4f}]; '
              f'velocidade maxima {velocidade:.4f}; esforco maximo {esforco:.3f} '
              f'{"N" if i == 2 else "N.m"} (limite URDF {limites_esforco[i]}).')
        if velocidade > limites_vel[i] or esforco > limites_esforco[i]:
            print('  ATENCAO: velocidade ou esforco supera o limite do URDF; atuacao requer revisao.')
    args.saida.mkdir(parents=True, exist_ok=True)
    graficos = plotar_graficos(tempo, q, qd, qdd, esforcos)
    for i, figura in enumerate(graficos, start=1):
        figura.savefig(args.saida / f'graficos_junta_{i}.png',
                       dpi=300, bbox_inches='tight')
    with (args.saida / 'movimento.csv').open('w', newline='') as arquivo:
        writer = csv.writer(arquivo)
        writer.writerow(['t_s', 'q1_rad', 'q2_rad', 'q3_m', 'qd1_rad_s', 'qd2_rad_s', 'qd3_m_s',
                         'qdd1_rad_s2', 'qdd2_rad_s2', 'qdd3_m_s2', 'tau1_Nm', 'tau2_Nm', 'f3_N',
                         'x_m', 'y_m', 'z_m'])
        writer.writerows(np.column_stack((tempo, q, qd, qdd, esforcos, real)))
    print(f'Resultados: {args.saida}', flush=True)
    if not args.sem_janelas:
        print(f'Reproducao visual: {args.velocidade:g}x, ate {args.fps:g} FPS.')
        cena = CenaURDF(links, juntas, q[0], desejado, pontos,
                        f'{titulo} - reproducao {args.velocidade:g}x')
        reproduzir(cena, tempo, q, real, args.velocidade, args.fps)
        # PyPlot ativa plt.ion(); block=True conserva as duas janelas abertas.
        plt.show(block=True)
    return tempo, q, qd, qdd, esforcos


if __name__ == '__main__':
    main()
