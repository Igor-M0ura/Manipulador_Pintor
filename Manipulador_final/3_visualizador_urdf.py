import numpy as np
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
import struct

from pathlib import Path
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

if not URDF.exists():
    raise FileNotFoundError(
        f"Nao encontrei {URDF}. Coloque o URDF ao lado deste arquivo."
    )

root = ET.parse(URDF).getroot()
links = {x.attrib["name"]: x for x in root.findall("link")}
juntas = []

for j in root.findall("joint"):
    origin = j.find("origin")
    axis = j.find("axis")
    xyz = vetor(origin.get("xyz") if origin is not None else None, [0, 0, 0])
    rpy = vetor(origin.get("rpy") if origin is not None else None, [0, 0, 0])
    eixo = vetor(axis.get("xyz") if axis is not None else None, [1, 0, 0])
    juntas.append({
        "parent": j.find("parent").attrib["link"],
        "child": j.find("child").attrib["link"],
        "type": j.attrib["type"],
        "origin": transformacao(xyz, rpy),
        "axis": eixo
    })

# Configuracao imovel: todas as juntas moveis em zero.
q_zero = {"joint_1": 0.0, "joint_2": 0.0, "joint_3": 0.0}
transformacoes = {"base_link": np.eye(4)}

def montar(link_atual):
    for j in juntas:
        if j["parent"] != link_atual:
            continue
        # O nome da junta e recuperado pelo elo filho.
        joint_xml = next(
            item for item in root.findall("joint")
            if item.find("child").attrib["link"] == j["child"]
        )
        nome = joint_xml.attrib["name"]
        valor = q_zero.get(nome, 0.0)
        T = (
            transformacoes[link_atual]
            @ j["origin"]
            @ movimento_junta(j["type"], j["axis"], valor)
        )
        transformacoes[j["child"]] = T
        montar(j["child"])

montar("base_link")

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")
colecoes = []

for nome_link, link in links.items():
    T_link = transformacoes.get(nome_link)
    if T_link is None:
        continue

    for visual in link.findall("visual"):
        mesh = visual.find("./geometry/mesh")
        if mesh is None:
            continue

        nome_mesh = mesh.attrib["filename"]
        if nome_mesh.startswith("package://"):
            nome_mesh = nome_mesh.split("/", 3)[-1]
        caminho = PASTA / nome_mesh

        if not caminho.exists():
            raise FileNotFoundError(f"Mesh nao encontrado: {caminho}")

        vertices, faces = ler_stl(caminho)
        vertices *= vetor(mesh.get("scale"), [1, 1, 1])

        origem = visual.find("origin")
        xyz = vetor(origem.get("xyz") if origem is not None else None, [0, 0, 0])
        rpy = vetor(origem.get("rpy") if origem is not None else None, [0, 0, 0])
        V_hom = np.column_stack((vertices, np.ones(len(vertices))))

        V_visual = V_hom @ transformacao(xyz, rpy).T

        V_mundo = V_visual @ T_link.T

        vertices_mundo = V_mundo[:, :3]

        material = visual.find("./material/color")
        cor = vetor(material.get("rgba") if material is not None else None,
                    [0.7, 0.7, 0.7, 1.0])

        colecao = Poly3DCollection(
            vertices_mundo[faces],
            facecolors=[cor],
            edgecolors="none"
        )
        ax.add_collection3d(colecao)
        colecoes.append((colecao, vertices_mundo))

# Ajusta os limites usando a geometria carregada.
todos = np.vstack([v for _, v in colecoes])
minimos = todos.min(axis=0)
maximos = todos.max(axis=0)
centro = (minimos + maximos) / 2
raio = max((maximos - minimos).max() / 2, 0.1) * 1.15

ax.set_xlim(centro[0]-raio, centro[0]+raio)
ax.set_ylim(centro[1]-raio, centro[1]+raio)
ax.set_zlim(min(0, minimos[2]-0.05), maximos[2]+0.1)
ax.set_box_aspect((1, 1, 1))
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.set_title("Modelo URDF - configuracao estatica")
plt.show()
