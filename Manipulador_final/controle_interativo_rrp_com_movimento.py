import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


PASTA = Path(__file__).resolve().parent
URDF = PASTA / "manipulador_rrp.urdf"
NOMES_JUNTAS = ("joint_1", "joint_2", "joint_3")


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
        if 84 + 50 * n == len(dados):
            vertices = np.empty((3 * n, 3))
            faces = np.arange(3 * n).reshape(-1, 3)
            for i in range(n):
                v = struct.unpack_from("<12fH", dados, 84 + 50 * i)
                vertices[3*i:3*i+3] = np.array(v[3:12]).reshape(3, 3)
            return vertices, faces

    texto = dados.decode("utf-8", errors="ignore")
    vertices = []
    for linha in texto.splitlines():
        p = linha.strip().split()
        if p and p[0].lower() == "vertex":
            vertices.append([float(p[1]), float(p[2]), float(p[3])])
    if not vertices or len(vertices) % 3:
        raise ValueError(f"Arquivo STL inválido: {caminho}")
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
        T[:3, :3] = np.eye(3) + np.sin(valor) * K + (1 - np.cos(valor)) * (K @ K)
    else:
        raise ValueError(f"Tipo de junta não suportado: {tipo}")
    return T


def carregar_modelo():
    root = ET.parse(URDF).getroot()
    links = {link.attrib["name"]: link for link in root.findall("link")}
    juntas = {}
    for junta in root.findall("joint"):
        origem = junta.find("origin")
        eixo = junta.find("axis")
        limite = junta.find("limit")
        juntas[junta.attrib["name"]] = {
            "parent": junta.find("parent").attrib["link"],
            "child": junta.find("child").attrib["link"],
            "type": junta.attrib["type"],
            "origin": transformacao(
                vetor(origem.get("xyz") if origem is not None else None, [0, 0, 0]),
                vetor(origem.get("rpy") if origem is not None else None, [0, 0, 0]),
            ),
            "axis": vetor(eixo.get("xyz") if eixo is not None else None, [1, 0, 0]),
            "limits": (
                float(limite.get("lower", "-inf")),
                float(limite.get("upper", "inf")),
            ) if limite is not None else (-np.inf, np.inf),
        }
    return links, juntas


def cinematica_direta(juntas, q):
    # Retorna as transformações de todos os links para q = [rad, rad, m]
    transformacoes = {"base_link": np.eye(4)}

    def montar(parent):
        for nome, junta in juntas.items():
            if junta["parent"] == parent:
                valor = q.get(nome, 0.0)
                transformacoes[junta["child"]] = (
                    transformacoes[parent]
                    @ junta["origin"]
                    @ movimento_junta(junta["type"], junta["axis"], valor)
                )
                montar(junta["child"])

    montar("base_link")
    return transformacoes


def cinematica_inversa(juntas, xyz):
    # IK analitica da cadeia RRP usada no visualizador: eixos Z, Y e X
    neutro = cinematica_direta(juntas, {})
    link_ombro = juntas["joint_2"]["child"]
    pivo = neutro[link_ombro][:3, 3]
    comprimento = np.linalg.norm(
        neutro["end_effector"][:3, 3] - pivo
    )

    deslocamento = np.asarray(xyz, dtype=float) - pivo
    x, y, z = deslocamento
    q1 = np.arctan2(y, x)
    q2 = np.arctan2(-z, np.hypot(x, y))
    q3 = np.linalg.norm(deslocamento) - comprimento
    return {"joint_1": q1, "joint_2": q2, "joint_3": q3}


def verificar_limites(juntas, q):
    # Verifica os tamanhos limites do URDF
    # Pode ser ignorado para demonstrações

    for nome in NOMES_JUNTAS:
        inferior, superior = juntas[nome]["limits"]
        valor = q[nome]
        if valor < inferior - 1e-9 or valor > superior + 1e-9:
            unidade = "m" if juntas[nome]["type"] == "prismatic" else "rad"
            raise ValueError(
                f"{nome} = {valor:.4f} {unidade} está fora dos limites "
                f"[{inferior:.4f}, {superior:.4f}] {unidade} definidos no URDF."
            )


def criar_visualizador(links, juntas):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    malhas = []

    pose_inicial = cinematica_direta(juntas, {})
    for nome, link in links.items():
        for visual in link.findall("visual"):
            mesh = visual.find("./geometry/mesh")
            if mesh is None:
                continue
            arquivo = mesh.attrib["filename"]
            if arquivo.startswith("package://"):
                arquivo = arquivo.split("/", 3)[-1]
            vertices, faces = ler_stl(PASTA / arquivo)
            vertices *= vetor(mesh.get("scale"), [1, 1, 1])
            origem = visual.find("origin")
            T_visual = transformacao(
                vetor(origem.get("xyz") if origem is not None else None, [0, 0, 0]),
                vetor(origem.get("rpy") if origem is not None else None, [0, 0, 0]),
            )
            vertices_h = np.column_stack((vertices, np.ones(len(vertices))))
            vertices_h = vertices_h @ T_visual.T
            material = visual.find("./material/color")
            cor = vetor(
                material.get("rgba") if material is not None else None,
                [0.7, 0.7, 0.7, 1],
            )
            mundo = vertices_h @ pose_inicial[nome].T
            colecao = Poly3DCollection(
                mundo[faces, :3], facecolors=[cor], edgecolors="none"
            )
            ax.add_collection3d(colecao)
            malhas.append((nome, vertices_h, faces, colecao))

    # Define limites fixos a partir da geometria e de uma região de visualização.
    todos = []
    for nome, vertices_h, _, _ in malhas:
        mundo = vertices_h @ pose_inicial[nome].T
        todos.append(mundo[:, :3])
    if todos:
        pontos = np.vstack(todos)
        minimo, maximo = pontos.min(axis=0), pontos.max(axis=0)
        centro = (minimo + maximo) / 2
        raio = max((maximo - minimo).max() / 2, 0.5) * 1.5
    else:
        centro, raio = np.zeros(3), 2.0
    ax.set_xlim(centro[0] - raio, centro[0] + raio)
    ax.set_ylim(centro[1] - raio, centro[1] + raio)
    ax.set_zlim(centro[2] - raio, centro[2] + raio)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=24, azim=40)
    ax.set_title("Manipulador RRP - controle por cinemática direta/inversa")

    def atualizar(q):
        """Atualiza a geometria para uma configuração instantânea das juntas."""
        poses = cinematica_direta(juntas, q)
        for nome, vertices_h, faces, colecao in malhas:
            mundo = vertices_h @ poses[nome].T
            colecao.set_verts(mundo[faces, :3])
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        return poses

    def mover_suave(q_inicial, q_final, duracao=2.0, fps=30):
        """
        Interpola as coordenadas das juntas entre a pose atual e a desejada.
        A interpolação é no espaço das juntas (não impõe uma linha reta
        para o efetuador no espaço cartesiano).
        """
        numero_quadros = max(2, int(duracao * fps))
        for i in range(1, numero_quadros + 1):
            s = i / numero_quadros
            q_intermediario = {
                nome: (1.0 - s) * q_inicial[nome] + s * q_final[nome]
                for nome in NOMES_JUNTAS
            }
            atualizar(q_intermediario)
            plt.pause(1.0 / fps)
        return q_final.copy()

    plt.ion()
    plt.show(block=False)
    q_inicial = {nome: 0.0 for nome in NOMES_JUNTAS}
    atualizar(q_inicial)
    return atualizar, mover_suave


def imprimir_ajuda():
    print("\nComandos disponíveis:")
    print("  D q1 q2 d3   Cinemática direta: ângulos em graus e deslocamento em metros")
    print("  I x y z      Cinemática inversa: coordenadas cartesianas em metros")
    print("  H            Mostra esta ajuda")
    print("  S            Mostra a pose atual")
    print("  X            Encerra o programa\n")


def main():
    if not URDF.exists():
        raise FileNotFoundError(f"Não encontrei o URDF: {URDF}")

    links, juntas = carregar_modelo()
    atualizar, mover_suave = criar_visualizador(links, juntas)
    q_atual = {nome: 0.0 for nome in NOMES_JUNTAS}
    imprimir_ajuda()

    while True:
        try:
            entrada = input("Comando (H para ajuda): ").strip()
            if not entrada:
                continue
            partes = entrada.replace(",", " ").split()
            comando = partes[0].upper()

            if comando == "X":
                break
            elif comando == "H":
                imprimir_ajuda()
                continue
            elif comando == "S":
                T = cinematica_direta(juntas, q_atual)["end_effector"]
                p = T[:3, 3]
                print(f"Juntas atuais: q1={np.degrees(q_atual['joint_1']):.2f}°, "
                      f"q2={np.degrees(q_atual['joint_2']):.2f}°, "
                      f"d3={q_atual['joint_3']:.4f} m")
                print(f"Efetuador: x={p[0]:.4f}, y={p[1]:.4f}, z={p[2]:.4f} m")
                continue

            if comando == "D":
                if len(partes) != 4:
                    print("Uso: D q1_graus q2_graus d3_m")
                    continue
                q = {
                    "joint_1": np.radians(float(partes[1])),
                    "joint_2": np.radians(float(partes[2])),
                    "joint_3": float(partes[3]),
                }
                mover_suave(q_atual, q)
                p = cinematica_direta(juntas, q)["end_effector"][:3, 3]
                q_atual = q.copy()
                print("Cinemática direta:")
                print(f"  Coordenadas do efetuador: x={p[0]:.4f}, y={p[1]:.4f}, z={p[2]:.4f} m")

            elif comando == "I":
                if len(partes) != 4:
                    print("Uso: I x_m y_m z_m")
                    continue
                xyz = np.array([float(v) for v in partes[1:4]])
                q = cinematica_inversa(juntas, xyz)
                mover_suave(q_atual, q)
                q_atual = q.copy()
                p_real = cinematica_direta(juntas, q)["end_effector"][:3, 3]
                erro = np.linalg.norm(p_real - xyz)
                print("Cinemática inversa:")
                print(f"  Posições das juntas: q1={np.degrees(q['joint_1']):.2f}°, "
                      f"q2={np.degrees(q['joint_2']):.2f}°, d3={q['joint_3']:.4f} m")
                print(f"  Posição alcançada: x={p_real[0]:.4f}, y={p_real[1]:.4f}, z={p_real[2]:.4f} m")
                print(f"  Erro cartesiano: {erro:.6f} m")
            else:
                print("Comando não reconhecido. Digite H para ver as opções.")

        except ValueError as erro:
            print(f"Entrada inválida ou posição não permitida: {erro}")
        except (KeyboardInterrupt, EOFError):
            print("\nEncerrando...")
            break

    plt.ioff()
    plt.close("all")


if __name__ == "__main__":
    main()
