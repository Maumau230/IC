# INSTITUTO SUPERIOR DE ENGENHARIA DE COIMBRA
## Licenciatura em Engenharia Informática — Inteligência Computacional 2026/2027
### Projeto Fase II (Meta 2): Otimização do Modelo de Classificação com Inteligência de Enxame

---

# OTIMIZAÇÃO DE UMA REDE NEURONAL CONVOLUCIONAL COM INTELIGÊNCIA DE ENXAME PARA CLASSIFICAÇÃO DE ANOMALIAS RODOVIÁRIAS
### Análise Experimental e Comparativa entre PSO e GWO

**Trabalho realizado por:** Grupo de Trabalho  
**Docente:** Equipa Docente de Inteligência Computacional  
**Data de entrega:** 8 de Novembro de 2026  

---

## 1. Computação de Enxame (Swarm Intelligence)

### 1.1. Em que consiste e princípios fundamentais
A **Inteligência de Enxame** (*Swarm Intelligence*) é uma área da Inteligência Computacional inspirada nos comportamentos coletivos observados na natureza, como o voo sincronizado de bandos de pássaros, a organização de colónias de formigas ou a caça coordenada em matilhas. O conceito começou a ser explorado no final dos anos 80 por Beni e Wang na área da robótica celular e foi mais tarde popularizado por Bonabeau, Dorigo e Theraulaz.

A ideia principal é simples: sistemas formados por múltiplos agentes com capacidades individuais muito simples, sem qualquer líder central a coordená-los, conseguem através de interações locais entre si e com o meio resolver problemas globais de grande complexidade. A este fenómeno dá-se o nome de **comportamento emergente**.

O funcionamento deste tipo de sistemas assenta em quatro princípios fundamentais:
* **Auto-organização:** A organização do grupo surge naturalmente de dentro para fora, através de regras locais simples. Esta auto-organização depende de feedback positivo (que reforça e partilha boas soluções encontradas por um elemento), feedback negativo (que evita que todos os agentes façam a mesma coisa ou esgotem recursos), alguma aleatoriedade (que ajuda a explorar novas áreas do espaço de procura) e múltiplas interações entre os indivíduos.
* **Descentralização e Robustez:** Não existe um ponto único de falha no sistema. Se uma partícula ou um lobo individual falhar, tomar uma má decisão ou ficar preso numa zona sem interesse, o enxame como um todo continua a funcionar e a procurar o objetivo comum.
* **Escalabilidade e Flexibilidade:** A lógica do algoritmo funciona de forma equivalente com um número reduzido de indivíduos (como as 4 partículas que utilizámos para cumprir as restrições de tempo de CPU recomendadas) ou com dezenas de agentes, adaptando-se com facilidade a alterações nas condições do problema.
* **Estigmergia:** Forma de comunicação indireta através da modificação do ambiente físico ou virtual. O exemplo clássico é o rasto de feromonas das formigas, em que a ação de um agente altera o estado do meio e guia as decisões dos agentes seguintes sem necessidade de comunicação direta contínua.

### 1.2. Mecanismos de cooperação e pesquisa coletiva
Em qualquer problema de otimização existe um compromisso obrigatório entre dois movimentos opostos: a **Exploração** (*Exploration*) e a **Explotação** (*Exploitation*). A exploração corresponde à capacidade de o algoritmo percorrer áreas novas e dispersas do espaço de procura, garantindo que não fica agarrado a um mínimo local pouco interessante. A explotação, por sua vez, foca-se em refinar e afinar soluções em torno das regiões promissoras que já foram detetadas.

Na inteligência de enxame, a cooperação entre os agentes equilibra estes dois movimentos. Cada indivíduo move-se tendo em conta duas forças: a sua própria experiência (a melhor posição que já encontrou individualmente) e a experiência partilhada do grupo (a melhor posição conhecida pelo conjunto dos indivíduos). Conforme as iterações avançam, o grupo vai concentrando a sua amostragem em torno dos melhores vales de erro encontrados.

### 1.3. Principais aplicações práticas
Estes algoritmos têm tido grande aplicação prática na engenharia e na indústria, nomeadamente em:
* **Problemas de Otimização Combinatória:** Problemas do caixeiro-viajante, planeamento de rotas de transporte e distribuição, e escalonamento de tarefas em centros de dados e servidores na nuvem.
* **Engenharia e Modelação Contínua:** Dimensionamento estrutural de peças, sintonização de parâmetros de controladores industriais e gestão de fluxos de potência em redes elétricas de energia.
* **Robótica Coletiva:** Controlo de grupos de pequenos robôs móveis ou drones em missões cooperativas de busca e salvamento em cenários de catástrofe ou mapeamento de terrenos.

### 1.4. Como podem ser utilizados na otimização de redes neuronais
No treino e ajuste de redes neuronais, a Inteligência de Enxame pode ser aplicada a três níveis distintos:
1. **Otimização de Pesos (Neuroevolução):** Substituição ou complemento da retropropagação (*Backpropagation*) tradicional por algoritmos de enxame para encontrar os pesos sinápticos da rede, o que é útil em funções de perda ruidosas ou com muitos patamares.
2. **Pesquisa de Arquitetura (NAS):** Descoberta automática do número ideal de camadas, tamanho dos filtros convolucionais ou conexões de atalho da rede.
3. **Otimização de Hiper-parâmetros (o foco deste trabalho):** Ajuste automático de parâmetros de configuração que não são aprendidos durante o treino, tais como a taxa de aprendizagem (*learning rate*), a percentagem de dropout para regularização ou o número de neurónios das camadas densas.

Comparativamente a abordagens tradicionais como a pesquisa em grelha (*Grid Search*) — que cresce exponencialmente com o número de parâmetros e gasta recursos em combinações sem futuro — ou a pesquisa aleatória (*Random Search*) — que sorteia configurações sem aprender nada com as anteriores —, os algoritmos de enxame conseguem aprender com as avaliações passadas e guiar os testes seguintes para zonas onde a rede obtém menor erro de validação, poupando tempo e esforço computacional.

---

## 2. Descrição e Análise dos Algoritmos

### 2.1. Particle Swarm Optimization (PSO)
O **Particle Swarm Optimization** (PSO) foi desenvolvido por Kennedy e Eberhart em 1995 com base em simulações do voo coordenado de bandos de pássaros à procura de comida. No PSO, cada configuração candidata de hiperparâmetros é vista como uma partícula que se move num espaço contínuo multidimensional.

Cada partícula $i$ tem associada uma posição $\vec{x}_i$ e uma velocidade $\vec{v}_i$. A cada iteração $t+1$, a velocidade e a posição são atualizadas de acordo com as seguintes expressões:

$$v_{i,d}^{(t+1)} = w \cdot v_{i,d}^{(t)} + c_1 \cdot r_1 \cdot (pbest_{i,d} - x_{i,d}^{(t)}) + c_2 \cdot r_2 \cdot (gbest_d - x_{i,d}^{(t)})$$

$$x_{i,d}^{(t+1)} = x_{i,d}^{(t)} + v_{i,d}^{(t+1)}$$

O significado de cada termo é o seguinte:
* O peso de inércia $w$ controla o quanto da velocidade anterior é mantido (evitando curvas bruscas);
* O coeficiente cognitivo $c_1$ mede a atração da partícula pela sua melhor posição individual histórica ($\vec{pbest}_i$);
* O coeficiente social $c_2$ mede a atração pela melhor solução encontrada pelo enxame como um todo ($\vec{gbest}$);
* $r_1, r_2$ são números aleatórios gerados uniformemente entre 0 e 1 que introduzem a componente estocástica indispensável.

#### Nota prática sobre a biblioteca SwarmPackagePy
Durante a análise do código da biblioteca utilizada nos laboratórios, identificámos duas particularidades importantes:
1. No PSO da biblioteca, a variável `Pbest` não guarda o histórico pessoal de cada partícula ao longo do tempo, mas sim a melhor partícula da iteração atual;
2. A biblioteca faz reavaliações redundantes da função objetivo nas partículas de topo a cada ciclo, totalizando 22 chamadas para 4 partículas em 3 iterações.

Para não desperdiçar tempo em treinos repetidos e manter as condições de teste justas, implementámos uma cache com dicionário Python (`self.cache`), que guarda os resultados de configurações já testadas e responde instantaneamente sem re-treinar o modelo.

---

### 2.2. Grey Wolf Optimizer (GWO)
O **Grey Wolf Optimizer** (GWO) foi proposto por Mirjalili et al. em 2014 e inspira-se na organização social e na estratégia de caça cooperativa dos lobos cinzentos (*Canis lupus*).

A alcateia tem uma hierarquia muito rigorosa dividida em quatro níveis:
* **Lobo Alfa ($\alpha$):** É o líder da alcateia e toma as decisões principais. No algoritmo, representa a melhor solução encontrada até ao momento;
* **Lobo Beta ($\beta$):** É o conselheiro do Alfa e ajuda a manter a disciplina do grupo. Corresponde à segunda melhor solução encontrada;
* **Lobo Delta ($\delta$):** São os batedores e sentinelas da alcateia. No algoritmo, é a terceira melhor solução;
* **Lobos Ómega ($\omega$):** São a base da alcateia e seguem as ordens dos três líderes para cercar e atacar a presa. Correspondem a todas as restantes soluções candidatas.

As regras matemáticas de cerco e ataque são modeladas através das fórmulas de distância e reposicionamento:

$$\vec{D} = |\vec{C} \cdot \vec{X}_p(t) - \vec{X}(t)|, \quad \vec{X}(t+1) = \vec{X}_p(t) - \vec{A} \cdot \vec{D}$$

onde:

$$\vec{A} = 2\vec{a} \cdot \vec{r}_1 - \vec{a}, \quad \vec{C} = 2 \cdot \vec{r}_2$$

Aqui, o parâmetro $\vec{a}$ vai descendo linearmente de 2 até 0 ao longo das iterações ($a = 2 - 2t/MaxIter$). Quando $|\vec{A}| > 1$, os lobos afastam-se da presa para explorar novas áreas do terreno (exploração); quando $|\vec{A}| \le 1$, aproximam-se para atacar e fechar o cerco (explotação). Como a melhor solução real não é conhecida à partida, cada lobo Ómega atualiza a sua posição calculando a média geométrica das três direções apontadas pelos líderes Alfa, Beta e Delta:

$$\vec{X}_1 = \vec{X}_\alpha - \vec{A}_1 \cdot |\vec{C}_1 \cdot \vec{X}_\alpha - \vec{X}|$$
$$\vec{X}_2 = \vec{X}_\beta - \vec{A}_2 \cdot |\vec{C}_2 \cdot \vec{X}_\beta - \vec{X}|$$
$$\vec{X}_3 = \vec{X}_\delta - \vec{A}_3 \cdot |\vec{C}_3 \cdot \vec{X}_\delta - \vec{X}|$$

$$\vec{X}(t+1) = \frac{\vec{X}_1 + \vec{X}_2 + \vec{X}_3}{3}$$

---

### 2.3. Comparação direta entre PSO e GWO

![Esquema Comparativo PSO vs GWO](Resultados_Meta2/Relatorios/Esquema_PSO_vs_GWO.png)
*Figura 1: Comparação esquemática do mecanismo de deslocamento: (A) no PSO a nova posição combina velocidade inercial, atração pessoal (pbest) e social (gbest); (B) no GWO os lobos são guiados pela média das posições dos três líderes (Alfa, Beta e Delta).*

As diferenças fundamentais entre os dois métodos podem sintetizar-se em três aspetos:
1. **Inércia vs. Atração Geométrica:** O PSO trabalha com velocidades contínuas. A inércia dá "balanço" à partícula, permitindo-lhe ultrapassar cristas de erro no espaço de hiperparâmetros. O GWO não tem velocidade nem momento: cada agente é recolocado diretamente na zona central delimitada pelos três melhores lobos.
2. **Controlo da Procura:** No GWO, a transição entre explorar e refinar é imposta diretamente pelo decaimento do parâmetro $a$ de 2 a 0. No PSO, essa transição depende do amortecimento da inércia e do equilíbrio entre os pesos $c_1$ e $c_2$.
3. **Risco de Mínimos Locais:** Se os lobos Alfa, Beta e Delta ficarem os três presos num mesmo vale subótimo logo no início, toda a alcateia converge prematuramente para lá. O PSO, por manter velocidade e inércia em cada partícula, tende a manter maior diversidade durante as iterações.

---

## 3. Otimização de Hiper-parâmetros

### 3.1. Dados utilizados e modelo de classificação
O trabalho prático foca-se na deteção e classificação de anomalias na infraestrutura rodoviária a partir de fotografias digitais ("Road Issues Dataset"). O conjunto de dados contém um total de 6113 imagens a cores distribuídas por 5 classes muito desiguais em número:
* **Pothole Issues (Buracos na estrada):** 3348 imagens (54.8%) — classe maioritária com mais de metade dos dados;
* **Broken Road Sign Issues (Sinais danificados):** 1793 imagens (29.3%);
* **Damaged Road Issues (Deformações e piso degradado):** 677 imagens (11.1%);
* **Mixed Issues (Sobreposição de danos diferentes):** 191 imagens (3.1%) — classe minoritária e com grande ambiguidade visual;
* **Illegal Parking Issues (Estacionamento indevido):** 104 imagens (1.7%) — classe muito rara.

Para garantir que a comparação é válida em relação à Meta I, utilizou-se a mesma divisão estratificada com semente fixa (`seed=42`): 70% para treino (4279 imagens), 15% para validação (917 imagens) e 15% para teste final (917 imagens). Como as classes são muito desiguais, foram calculados pesos inversamente proporcionais (Sign: 0.682; Damaged: 1.805; Parking: 11.723; Mixed: 6.387; Pothole: 0.365), penalizando mais os erros nas classes com menos amostras.

O modelo base foi a `CNN_B_cw` da Meta I. A rede recebe imagens a 128x128 pixels com 3 canais e aplica aumento de dados durante o treino (inversão horizontal, 5% de rotação e 10% de zoom). O extrator de características é composto por 4 blocos convolucionais sucessivos com 32, 64, 128 e 256 filtros (convoluções 3x3 com ativação ReLU), cada um com BatchNormalization e MaxPooling (2x2). Segue-se uma camada GlobalAveragePooling2D, uma camada Densa totalmente ligada, uma camada de Dropout e uma camada de saída Softmax para as 5 classes.

---

### 3.2. Hiper-parâmetros a otimizar
Escolhemos otimizar três hiperparâmetros fundamentais do modelo:
1. **Taxa de Aprendizagem ($lr$):** Controla o tamanho dos passos do otimizador Adam. Como o comportamento varia por ordens de grandeza, a pesquisa foi feita em escala logarítmica entre -4.0 e -2.3, o que corresponde a valores reais de $lr$ entre $0.0001$ ($1\times 10^{-4}$) e $0.00501$. Um $lr$ muito baixo treina muito devagar; um $lr$ muito alto desestabiliza o modelo e impede a convergência.
2. **Taxa de Dropout:** Varia entre 0.10 e 0.50 na camada densa, desligando aleatoriamente neurónios para combater o sobreajuste (*overfitting*).
3. **Número de Neurónios da Camada Densa:** Varia entre 64 e 256 neurónios (convertido para inteiro), definindo a capacidade de representação do classificador.

---

### 3.3. Metodologia experimental e função objetivo
Treinar redes neuronais completas é computacionalmente muito pesado em CPU. Seguindo as recomendações do enunciado para tornar a execução viável sem perder rigor científico, estruturámos a experiência da seguinte forma:
* **Função Objetivo com Avaliação Rápida (Proxy):** Durante a procura do enxame, a rede é treinada apenas durante 2 épocas sobre um subconjunto de 20% do treino (856 imagens), mantendo a proporção de cada classe. No final dessas 2 épocas, mede-se a perda de validação ponderada com pesos de classe no conjunto de validação oficial (917 imagens). O algoritmo tenta minimizar este valor ($\min \text{val\_loss}$).
* **Orçamento Justo e Equivalente:** Usámos 4 indivíduos e 3 iterações para o PSO e para o GWO, garantindo um teto de no máximo 16 treinos reais por algoritmo. Ambos começaram com a mesma semente aleatória e a mesma população inicial. O sistema de cache evitou repetições causadas pelas chamadas extras da biblioteca.
* **Treino Final dos Melhores Modelos:** A melhor configuração encontrada por cada algoritmo é depois colocada a treinar no conjunto de treino completo (4279 imagens) durante 25 épocas, com EarlyStopping (paciência de 6 épocas com restauração dos melhores pesos). O modelo de referência (com os hiperparâmetros padrão da Meta I: $lr=0.0005$, $dropout=0.40$, $dense=128$) foi também retreinado exatamente nas mesmas condições de 25 épocas para servir de comparação direta e justa.
* **Avaliação no Teste Independente:** Todos os modelos finais foram avaliados exclusivamente no conjunto de teste (917 imagens), que nunca foi utilizado em nenhuma fase da pesquisa de hiperparâmetros.

---

### 3.4. Resultados obtidos e comparação

![Tabela Resumo dos Resultados](Resultados_Meta2/Relatorios/Tabela_Visual_Comparativa.png)
*Figura 2: Resumo comparativo das configurações ótimas encontradas, custo computacional e resultados no conjunto de teste independente.*

![Gráfico Comparativo de Modelos](Resultados_Meta2/Relatorios/Grafico_Comparativo_Modelos.png)
*Figura 3: Comparação gráfica dos modelos: à esquerda, a accuracy global e F1-score macro no teste; à direita, o tempo de treino em minutos e o número de épocas até à convergência com EarlyStopping.*

* **Análise do Esforço Computacional:** O PSO realizou 13 treinos reais de redes em 742 segundos (~12.4 minutos de procura), tendo a cache poupado 10 treinos repetidos (23 chamadas da biblioteca). O GWO fez 16 treinos reais em 912 segundos (~15.2 minutos), tendo a cache poupado 11 repetições (27 chamadas). O tempo de cada treino rápido de 2 épocas foi muito semelhante em ambos (~57 segundos por avaliação).
* **Diferenças nas configurações encontradas:** O PSO convergiu para uma taxa de aprendizagem suave e segura ($lr = 0.000126$), com mais regularização ($dropout = 0.446$) e uma camada densa mais larga (179 neurónios). Já o GWO encontrou uma taxa de aprendizagem muito mais agressiva ($lr = 0.003333$, cerca de 26 vezes superior à do PSO), com menos dropout (0.362) e 187 neurónios.

![Curva de Convergencia PSO vs GWO](Resultados_Meta2/Convergencia/Convergencia_PSO_vs_GWO.png)
*Figura 4: Evolução da melhor perda de validação acumulada (val_loss no proxy de 2 épocas) ao longo das avaliações do PSO e do GWO.*

Como se observa na Figura 4, na fase de pesquisa rápida de 2 épocas o GWO conseguiu atingir uma perda ligeiramente mais baixa ($val\_loss = 1.4234$) do que o PSO ($1.4895$). Isso aconteceu porque, em apenas duas épocas de treino, passos de gradiente maiores ($lr$ alto) fazem descer o erro inicial mais depressa. No entanto, como veremos a seguir, essa mesma agressividade prejudicou o modelo no treino longo.

---

### 3.5. Dinâmica do treino final e curvas de aprendizagem

![Curvas Treino Referencia](Resultados_Meta2/Curvas/Curvas_CNN_Referencia.png)
*Figura 5: Curvas de treino e validação da CNN Referência (25 épocas completas, lr=0.0005, dropout=0.40, dense=128).*

![Curvas Treino PSO](Resultados_Meta2/Curvas/Curvas_CNN_Otimizada_PSO.png)
*Figura 6: Curvas de treino e validação da CNN Otimizada por PSO (11 épocas com EarlyStopping, lr=0.000126, dropout=0.446, dense=179).*

![Curvas Treino GWO](Resultados_Meta2/Curvas/Curvas_CNN_Otimizada_GWO.png)
*Figura 7: Curvas de treino e validação da CNN Otimizada por GWO (14 épocas com EarlyStopping, lr=0.003333, dropout=0.362, dense=187).*

Da observação das curvas de treino destacam-se três pontos fundamentais:
* **CNN de Referência (Figura 5):** Treinou durante as 25 épocas completas (demorou cerca de 45.6 minutos). A perda de validação estabilizou cedo e começou a oscilar após a época 10, mostrando que a taxa padrão de 0.0005 tinha dificuldade em afinar melhor os pesos.
* **CNN Otimizada por PSO (Figura 6):** Com a taxa mais suave de 0.000126 e dropout de 0.45, a curva de perda desceu com grande regularidade e estabilidade até à época 5. Como a perda de validação parou de descer significativamente, o EarlyStopping entrou em ação na época 11 e restaurou os melhores pesos, poupando mais de 25 minutos de treino (~20.1 minutos no total) e evitando sobreajuste.
* **CNN Otimizada por GWO (Figura 7):** Devido à taxa de aprendizagem demasiado elevada (0.003333), o treino mostrou oscilações notórias tanto na perda de treino como na de validação. O modelo parou na época 14 (26 minutos) sem conseguir uma convergência estável.

---

### 3.6. Análise detalhada por classe no conjunto de teste

![Tabela Metricas Classes](Resultados_Meta2/Relatorios/Tabela_Visual_Classes.png)
*Figura 8: Desempenho detalhado de Precisão, Recall e F1-Score por classe no conjunto de teste independente (917 imagens).*

![Grafico Desempenho por Classe](Resultados_Meta2/Relatorios/Grafico_Desempenho_Por_Classe.png)
*Figura 9: Comparativo do F1-Score (à esquerda) e do Recall (à direita) para cada uma das 5 classes no conjunto de teste.*

![Matriz Confusao Referencia](Resultados_Meta2/Matrizes/Matriz_Confusao_CNN_Referencia_Normalizada.png)
*Figura 10: Matriz de confusão normalizada da CNN Referência (Accuracy Global = 68.59%).*

![Matriz Confusao PSO](Resultados_Meta2/Matrizes/Matriz_Confusao_CNN_Otimizada_PSO_Normalizada.png)
*Figura 11: Matriz de confusão normalizada da CNN Otimizada por PSO (Accuracy Global = 74.37% — Modelo Vencedor).*

![Matriz Confusao GWO](Resultados_Meta2/Matrizes/Matriz_Confusao_CNN_Otimizada_GWO_Normalizada.png)
*Figura 12: Matriz de confusão normalizada da CNN Otimizada por GWO (Accuracy Global = 66.09%).*

Ao cruzar os gráficos e as matrizes de confusão, percebe-se exatamente onde o PSO ganhou a vantagem:
1. **Grande ganho na classe de Buracos (Pothole Issues):** Esta classe é a mais importante do dataset, representando 502 das 917 imagens de teste (54.7%). Enquanto o modelo de Referência detetou apenas 65.3% dos buracos e o GWO 67.3%, o modelo otimizado por PSO acertou em **80.3% deles**, com uma precisão de 83.8% (F1 de 0.820). O facto de acertar em mais 75 buracos foi o principal responsável por fazer subir a accuracy global para **74.37%**.
2. **Melhoria no Pavimento Danificado (Damaged Road):** Na classe de estrada degradada, o PSO melhorou muito a precisão (55.9% face aos 29.0% da referência e 38.5% do GWO), cortando para metade os falsos positivos e subindo o F1 de 0.368 para 0.536.
3. **O desafio das classes raras:** A classe de Estacionamento Indevido (apenas 16 imagens de teste) manteve um recall razoável de 62.5% no PSO, enquanto no GWO caiu para apenas 6.2%. A classe de Danos Mistos (Mixed Issues, 29 imagens) continuou a ser a mais difícil de todas para os três modelos, por ter imagens que misturam sinais partidos, fendas e buracos ao mesmo tempo. O modelo do PSO preferiu não arriscar previsões incertas nesta classe, o que evitou estragar a precisão das outras categorias.

---

## 4. Conclusões e Discussão dos Resultados

### 4.1. Principais resultados e conclusões da experiência
O trabalho prático da Meta 2 permitiu aplicar com sucesso algoritmos de Inteligência de Enxame à otimização de uma rede neuronal convolucional num problema real de engenharia informática. O algoritmo **PSO (Particle Swarm Optimization)** foi o claro vencedor dos testes, alcançando uma **Accuracy Global de 74.37% no conjunto de teste independente**. Este valor representa um ganho de quase 6 pontos percentuais em relação ao modelo de referência retreinado em 25 épocas (68.59%) e supera também o modelo da Meta I que tinha sido treinado durante 40 épocas completas (71.21%).

Além da melhoria na qualidade das previsões, o modelo do PSO mostrou uma eficiência computacional assinalável: com a atuação do EarlyStopping, o treino final estabilizou na época 11, demorando apenas cerca de 20 minutos (menos de metade do tempo que a referência precisou para completar as 25 épocas).

### 4.2. Discussão crítica: O que aconteceu com o GWO?
Um dos aspetos mais interessantes e pedagógicos desta experiência foi o contraste entre o resultado do GWO na fase de procura rápida e o seu resultado no treino final. Na fase de procura com o proxy de 2 épocas, o GWO parecia ser o melhor algoritmo, tendo atingido uma perda de validação mais baixa (1.4234) do que o PSO (1.4895). Isto aconteceu porque o GWO escolheu uma taxa de aprendizagem alta ($lr = 0.003333$). Em poucas épocas num subset pequeno, uma taxa mais agressiva dá passos de gradiente maiores e faz descer a função de perda mais rapidamente no arranque.

No entanto, quando colocámos essa mesma configuração a treinar a sério durante 25 épocas com o dataset completo, essa taxa alta revelou-se um problema: gerou oscilações em torno dos mínimos de erro e levou à paragem prematura na época 14, acabando com uma accuracy modesta de 66.09% no teste.

Em contrapartida, o PSO convergiu para uma taxa de aprendizagem moderada e suave ($lr = 0.000126$), compensando a menor velocidade de passo com mais neurónios na camada densa (179) e uma boa percentagem de dropout (0.446). Esta combinação garantiu estabilidade ao longo do treino e produziu a melhor capacidade de generalização.

### 4.3. Vantagens, limitações e trabalho futuro
Como principal vantagem, ficou demonstrado que os algoritmos de enxame conseguem explorar o espaço de hiperparâmetros de forma muito mais inteligente do que uma pesquisa cega, aprendendo com as avaliações já feitas. A utilização de uma cache simples em memória foi essencial para evitar perdas de tempo causadas pelas reavaliações da biblioteca `SwarmPackagePy`.

A principal limitação observada prende-se com o facto de a avaliação rápida em poucas épocas poder beneficiar temporariamente taxas de aprendizagem inflacionadas, como sucedeu no GWO.

Como trabalho futuro, sugerem-se três melhorias:
1. Utilizar agendamento dinâmico da taxa de aprendizagem (como *Cosine Annealing*), permitindo começar mais rápido e desacelerar no fim;
2. Aplicar técnicas específicas de aumento de dados (ou geração sintética com *Mixup*) focadas nas classes minoritárias de estacionamento indevido e danos mistos;
3. Estender a otimização para procurar simultaneamente o melhor equilíbrio entre a precisão da rede e a sua velocidade de inferência, com vista à sua utilização em dispositivos embarcados em viaturas de fiscalização rodoviária.

---

### Referências Bibliográficas
1. Beni, G., & Wang, J. (1989). Swarm intelligence in cellular robotic systems. *Robots and Biological Systems*, 703-712. Springer.
2. Bonabeau, E., Dorigo, M., & Theraulaz, G. (1999). *Swarm intelligence: from natural to artificial systems*. Oxford University Press.
3. Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization. *Proceedings of ICNN'95 - IEEE International Conference on Neural Networks*, 1942-1948.
4. Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014). Grey wolf optimizer. *Advances in Engineering Software*, 69, 46-61.
5. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
6. Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13(2).
