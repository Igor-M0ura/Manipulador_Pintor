# Manipulador Robótico RRP — Simulação, Cinemática e Dinâmica

Repositório dedicado ao desenvolvimento e à simulação computacional de um manipulador robótico com três graus de liberdade, composto por duas juntas rotativas e uma junta prismática (RRP).

O projeto utiliza Python para implementar os modelos cinemático e dinâmico do manipulador, simular trajetórias cartesianas, visualizar sua estrutura tridimensional e permitir o controle interativo de suas juntas.

## 1. Sobre o projeto

O manipulador desenvolvido possui três graus de liberdade:

- **Junta 1 — Rotativa:** movimentação angular em torno do eixo vertical.
- **Junta 2 — Rotativa:** movimentação angular responsável pela inclinação do braço.
- **Junta 3 — Prismática:** deslocamento linear associado ao mecanismo telescópico.

O projeto tem como objetivo avaliar o comportamento do manipulador durante a execução de movimentos e investigar os esforços necessários para sua atuação.

Para isso, foram desenvolvidas duas aplicações principais:

| Arquivo | Funcionalidade |
|---|---|
| `codigo5_tres_graficos_por_junta.py` | Simulação de trajetória, cálculos cinemáticos e dinâmicos e geração de gráficos. |
| `controle_interativo_rrp_com_movimento.py` | Controle manual do manipulador por meio de comandos articulares ou cartesianos. |

A representação geométrica do robô é definida por um arquivo URDF, enquanto os componentes tridimensionais são armazenados em arquivos STL.

## 2. Organização do repositório

A estrutura dos arquivos é:

```text
Manipulador_RRP/
│
├── 3_visualizador_urdf.py
├── 4_simulacao_urdf.py
├── codigo5_tres_graficos_por_junta.py
├── controle_interativo_rrp_com_movimento.py
├── manipulador_rrp.urdf
│
├── meshes/
│   ├── base_link.stl
│   ├── link_1.stl
│   ├── link_2.stl
│   ├── link_3.stl
│   └── pinhao_link.stl
│
├── resultados_codigo5/
│   ├── resultados.csv
│   ├── graficos_junta_1.png
│   ├── graficos_junta_2.png
│   └── graficos_junta_3.png
│
└── README.md
```


## 3. Instalação e dependências

O projeto foi desenvolvido em Python e utiliza bibliotecas para operações matemáticas, visualização gráfica e integração com modelos robóticos.

As principais dependências são:

- NumPy — operações matriciais e cálculos numéricos;
- Matplotlib — geração de gráficos e visualização;
- Robotics Toolbox for Python — suporte à representação e visualização do modelo robótico.

### Instalação

Recomenda-se utilizar um ambiente virtual Python para organizar as dependências.

No terminal, execute:

```bash
# Criar ambiente virtual
python -m venv .venv

# Ativar no Linux
source .venv/bin/activate

# Ativar no Windows
.venv\Scripts\activate

# Instalar dependências
pip install numpy matplotlib roboticstoolbox-python
```

Caso esteja utilizando Linux, também é necessário possuir um ambiente gráfico funcional para abrir as janelas de visualização do Matplotlib.

## 4. Simulação de trajetória e análise dinâmica

### Arquivo: `codigo5_tres_graficos_por_junta.py`

Esse programa realiza a simulação automatizada do manipulador, desde a definição da trajetória cartesiana até o cálculo dos esforços de atuação.

Seu funcionamento pode ser dividido nas seguintes etapas:

1. **Carregamento do modelo:** leitura do arquivo URDF, identificação dos elos, juntas, limites articulares e propriedades físicas.
2. **Cinemática direta:** cálculo das transformações homogêneas entre os elos e determinação da posição do efetuador final.
3. **Definição da trajetória:** geração de uma trajetória cartesiana em formato de zigue-zague.
4. **Cinemática inversa:** conversão das posições cartesianas desejadas em posições articulares.
5. **Análise cinemática:** cálculo das posições, velocidades e acelerações das juntas ao longo do tempo.
6. **Análise dinâmica:** determinação dos esforços necessários para executar o movimento, utilizando o formalismo de Euler-Lagrange.
7. **Visualização e exportação:** reprodução da movimentação e geração dos gráficos e arquivos de resultados.

### Execução

Com o ambiente virtual ativado e os arquivos organizados conforme a estrutura apresentada, execute:

```bash
python codigo5_tres_graficos_por_junta.py
```

O programa realiza os cálculos e apresenta a simulação do manipulador, além de gerar os arquivos de resultados.

### Trajetória

A trajetória padrão possui formato de zigue-zague no espaço cartesiano, simulando uma operação de varredura de uma superfície.

O movimento é definido por pontos de referência e utiliza interpolação polinomial de quinto grau para gerar posições intermediárias. Cada posição cartesiana é convertida em uma configuração articular por meio da cinemática inversa.

O programa também permite utilizar a trajetória original, de dimensões maiores, por meio da opção:

```bash
python codigo5_tres_graficos_por_junta.py --original
```

### Opções de execução

O programa disponibiliza opções adicionais para modificar a execução:

| Opção | Descrição |
|---|---|
| `--original` | Utiliza a versão original, de dimensões maiores, da trajetória em zigue-zague. |
| `--sem-janelas` | Executa os cálculos e salva os resultados sem abrir as janelas de visualização. |
| `--extrapolar` | Permite extrapolar os limites articulares definidos no URDF durante a simulação. |

A opção `--sem-janelas` é especialmente útil para executar os cálculos em ambientes sem interface gráfica.

Por exemplo:

```bash
python codigo5_tres_graficos_por_junta.py --sem-janelas
```

### Resultados gerados

Por padrão, os resultados são armazenados no diretório `resultados_codigo5/`.

São gerados:

- **Arquivo CSV:** contém os dados temporais da simulação, incluindo posições, velocidades, acelerações, esforços e coordenadas cartesianas do efetuador final.
- **Gráfico da junta 1:** apresenta posição, velocidade, aceleração e torque da primeira junta rotativa.
- **Gráfico da junta 2:** apresenta posição, velocidade, aceleração e torque da segunda junta rotativa.
- **Gráfico da junta 3:** apresenta posição, velocidade, aceleração e força da junta prismática.

## 5. Controle interativo

### Arquivo: `controle_interativo_rrp_com_movimento.py`

O segundo programa permite controlar manualmente o manipulador por meio de comandos fornecidos diretamente pelo terminal.

Diferentemente da simulação automatizada, que executa uma trajetória previamente definida, o controle interativo permite escolher individualmente a configuração desejada para o robô.

O programa oferece duas modalidades de comando:

- **Cinemática direta:** o usuário informa as posições das três juntas e o programa calcula a posição cartesiana do efetuador final.
- **Cinemática inversa:** o usuário informa uma posição cartesiana desejada e o programa calcula as posições articulares correspondentes.

A movimentação entre a configuração atual e a desejada é realizada gradualmente, por interpolação linear no espaço das juntas. A duração padrão do movimento é de 2 segundos, com atualização de 30 quadros por segundo.

### Execução

Para iniciar o programa:

```bash
python controle_interativo_rrp_com_movimento.py
```

Após a inicialização, será aberta uma janela de visualização tridimensional e o terminal ficará aguardando os comandos do usuário.

### Comandos disponíveis

| Comando | Função |
|---|---|
| `D` | Executa um movimento por cinemática direta. |
| `I` | Executa um movimento por cinemática inversa. |
| `S` | Exibe a configuração atual do manipulador. |
| `H` | Exibe a ajuda com os comandos disponíveis. |
| `X` | Encerra o programa. |

#### 5.1. Cinemática direta — comando `D`

Para movimentar o manipulador a partir das posições articulares, utilize:

```text
D theta1 theta2 d3
```

Os parâmetros são:

- `theta1`: posição angular da primeira junta, em graus;
- `theta2`: posição angular da segunda junta, em graus;
- `d3`: deslocamento da junta prismática, em metros.

Exemplo:

```text
D 30 45 0.10
```

Nesse exemplo, o manipulador será movimentado para:

- Primeira junta: 30°;
- Segunda junta: 45°;
- Junta prismática: 0,10 m.

Após a movimentação, o programa calcula e apresenta as coordenadas cartesianas alcançadas pelo efetuador final.

#### 5.2. Cinemática inversa — comando `I`

Para movimentar o manipulador a partir de uma posição cartesiana desejada, utilize:

```text
I x y z
```

Os parâmetros correspondem às coordenadas do efetuador final, em metros.

Exemplo:

```text
I 0.20 1.00 0.90
```

Nesse caso, o programa calcula as posições articulares necessárias para alcançar o ponto e, após o cálculo, o manipulador é movimentado gradualmente até a configuração encontrada. O terminal apresenta as posições articulares calculadas, a posição cartesiana alcançada e o erro em relação ao alvo solicitado.

#### 5.3. Consultar a configuração atual — comando `S`

Para consultar a posição atual do manipulador, utilize:

```text
S
```

O programa apresenta as posições das três juntas e as coordenadas cartesianas correspondentes ao efetuador final.

#### 5.4. Ajuda e encerramento

Para visualizar novamente as instruções:

```text
H
```

Para finalizar a execução:

```text
X
```

## 6. Modelo geométrico — URDF

O arquivo `manipulador_rrp.urdf` descreve a estrutura física e cinemática do manipulador.

Nele estão especificados:

- Conexões entre os elos;
- Tipos de juntas e respectivos eixos;
- Origens e orientações dos referenciais;
- Limites de movimentação;
- Massas dos componentes;
- Centros de massa;
- Tensores de inércia;
- Referências aos arquivos STL utilizados na representação tridimensional.

Os arquivos STL devem permanecer nos caminhos indicados no URDF para que a geometria seja carregada corretamente.

O modelo URDF é utilizado como referência para a representação tridimensional e para a obtenção dos parâmetros geométricos e físicos empregados nas rotinas de cálculo.

## 7. Observações importantes

- Os dois programas são independentes e podem ser executados separadamente.
- O arquivo URDF e os arquivos STL devem estar disponíveis para que o modelo tridimensional seja carregado corretamente.
- Os ângulos fornecidos ao controle interativo são informados em graus, enquanto os deslocamentos lineares e as coordenadas cartesianas são informados em metros.
- A interpolação do controle interativo ocorre no espaço das juntas. Portanto, o efetuador final não necessariamente percorre uma linha reta no espaço cartesiano durante esses movimentos.
- Os esforços calculados pela simulação representam estimativas obtidas a partir do modelo dinâmico e dos parâmetros físicos declarados no URDF. Sua utilização no dimensionamento definitivo dos atuadores requer validação dos parâmetros e das hipóteses adotadas.
- Esse repositório apresenta dois códigos extras: simulacao e visualizador. Ambos não são essências para o funcionamento do projeto, mas servem bem como debug em casos de alteração no código

## 8. Tecnologias utilizadas

- Python
- NumPy
- Matplotlib
- Robotics Toolbox for Python
- URDF — Unified Robot Description Format
- STL — representação geométrica tridimensional

---
