##
## Test 3 -- Rolling Window. Dataset: t_cap. Condition: extended (definition-variant replication). Model: gpt-mini.
## Sebastian Vallejo, July 2026
## Via OpenAI API
## Sequential (D5/D6) -- processes the fixed Test-3 sequence one call at a time,
## since each prediction conditions on the model's own prior predictions in the
## window. Window size 100, FIFO, filled with the model's OWN predictions (not
## gold, per R6), appended after the curated examples and before the closing
## instruction -- curated examples are never displaced.
##

from openai import OpenAI
from tqdm import tqdm
from collections import deque
import pandas as pd
import os
import re
import time
import json
from sklearn.metrics import f1_score

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    max_retries=8,
)

DATA_PATH = "../../../../data/parlacap/test3_sequence_t_cap.xlsx"
RESULTS_DIR = "../chapter4_prompttest/Test 3 rolling window/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

data = pd.read_excel(DATA_PATH).sort_values("seq_position").reset_index(drop=True)

TASK = "t_cap"
MODEL_TAG = "gpt-mini"
MODEL_STRING = "gpt-5.4-mini"
CONDITION = "extended"
WINDOW_SIZE = 100

CATEGORY_ORDER = ['Macroeconomics', 'Civil Rights', 'Health', 'Agriculture', 'Labor', 'Education', 'Environment', 'Energy', 'Immigration', 'Transportation', 'Law and Crime', 'Social Welfare', 'Housing', 'Domestic Commerce', 'Defense', 'Technology', 'Foreign Trade', 'International Affairs', 'Government Operations', 'Public Lands', 'Culture', 'Other']

PERSONA_AND_DEFS = """You are an expert at political text annotation. Your task is to classify parliamentary speeches into one Comparative Agendas Project (CAP) major policy topic. The speeches come from the parliaments of the United Kingdom, Bosnia-Herzegovina, Croatia, and Serbia, and may be in English, Bosnian, Croatian, or Serbian.

Assign exactly one of the following topics, using these descriptions:

Macroeconomics: domestic macroeconomic policy, such as the national economy, economic policy, inflation, interest rates, monetary policy, cost of living, unemployment rate, national budget, public debt, price control, tax enforcement, industrial growth.
Civil Rights: civil and minority rights, discrimination by race, gender, sexual orientation, or disability, voting rights, freedom of speech, religious freedoms, privacy and data protection, abortion rights, anti-government activity groups, religion and the Church.
Health: health care, health reforms, health insurance, the drug industry, medical facilities and workers, disease prevention and treatment, drug and alcohol abuse, mental health, medical research, medical liability.
Agriculture: agriculture policy, fishing, agricultural foreign trade, food marketing, subsidies to farmers, food inspection and safety, animal and crop disease, pest control, animal welfare, veterinary medicine, agricultural research.
Labor: labor and employment, employment programs, employee benefits, pensions, minimum wage, labor law, job training, labor unions, worker safety, youth and seasonal workers.
Education: education policy, primary and secondary schools, student loans and education finance, colleges and universities, school reforms, teachers, vocational training, school safety, libraries and teaching material, education research.
Environment: environmental policy, drinking water safety, air, noise and soil pollution, waste disposal, recycling, climate change, environmental hazards, species and forest protection, marine and freshwater environment, hunting, conservation, environmental research.
Energy: energy policy, electricity and utilities, nuclear energy and waste, natural gas and oil, drilling, oil spills, oil and gas prices, heat supply, gasoline regulation, coal, alternative and renewable energy, energy conservation and efficiency, energy research.
Immigration: immigration, refugees, citizenship, integration, residence permits, asylum applications, and offences or diseases linked to immigration.
Transportation: mass transportation, bus transport, motor vehicles, road construction and safety, parking, traffic accidents, air travel, rail travel and freight, maritime transport, inland waterways, transportation research.
Law and Crime: the control, prevention, and impact of crime, law enforcement agencies including border and customs, police, courts and prisons, terrorism, white collar crime, fraud, cyber-crime, drug trafficking, domestic violence, child welfare, family law, juvenile crime.
Social Welfare: social welfare policy, social services, poverty assistance for low-income families and the elderly, parental leave and child care, assistance for people with disabilities, discounts on public services, volunteer associations, charities, youth organizations.
Housing: housing, urban affairs and community development, the housing market, property tax, spatial planning, rural development, permits, construction inspection, illegal construction, low-income, rental, elderly and homeless housing, housing research.
Domestic Commerce: banking, finance and internal commerce, the stock exchange, investments, consumer finance, mortgages, credit, insurance, accounting regulation, bankruptcies, small business promotion, copyrights and patents, intellectual property, disaster preparedness and relief, consumer safety, regulation of tourism, sports and gambling, commerce research.
Defense: defense policy, military intelligence, espionage, weapons, military personnel and reserves, military buildings and courts, nuclear weapons, civil defense including firefighters and mountain rescue, homeland security, military aid and arms sales, prisoners of war, military waste disposal, defense alliances and operations, defense research.
Technology: science and technology transfer and cooperation, research policy, space programs, telecommunication regulation, broadcast media such as television, radio, newspapers and film, weather forecasting, geological surveys, the computer industry, cyber security.
Foreign Trade: foreign trade, trade negotiations, free trade agreements, import regulation, export promotion, subsidies, private business investment and corporate development, competitiveness, exchange rates, foreign investment and sales of companies abroad.
International Affairs: foreign policy and relations to other countries, the Ministry of Foreign Affairs, foreign aid, international agreements, international organizations such as the United Nations, NGOs, diplomacy, embassies, citizens abroad, border control, international finance including the World Bank and IMF and the finances of the EU, issues in a foreign country that do not impact the home country, human rights abroad, international terrorism.
Government Operations: general government operations, the work of multiple departments, public employees, postal services, nominations and appointments, mints, medals and coins, management of government property, government procurement, public scandal and impeachment, claims against the government, the state inspectorate and audit, anti-corruption policies, regulation of political campaigns and voter registration, census and statistics, local government and municipalities, decentralization, national holidays.
Public Lands: national parks, memorials, historic sites and protected areas, cultural sites and museums, use of public lands and forests, harbors and marinas, flood control, forest fires, livestock grazing.
Culture: cultural policy, the Ministry of Culture, public spending on culture, cultural employees, support of theatres and artists, allocation of national lottery funds, cultural heritage.
Other: speeches that do not address a policy agenda, including parliamentary procedure such as points of order, voting procedures and meeting logistics, interpersonal speech such as greetings, personal stories, tributes, interjections and arguments between members, and rhetorical speech such as jokes and literary references."""

EXAMPLES_TEXT = """Text: "The hon. Gentleman ignores the overall employment picture over the last Parliament, in which 2 million new jobs were created and unemployment fell by 1 million. It sounds to me as if the Labour party is starting this Parliament as it started the last one: in a mode of deficit denial and failing to face up to Britain's problems."
Reasoning: The speaker points to the overall employment picture across the economy, citing two million new jobs and unemployment falling by a million. Economy-wide jobs and unemployment are macroeconomic indicators, so the topic is Macroeconomics.
Answer: Macroeconomics

Text: "Kolegice Pusić, pratio sam vaše izlaganje. Slažem se potpuno da tijela koja kontroliraju sve dužnosnike, bez obzira na kojoj razini i na kojoj strani zaslužuju da imaju posebnu većinu, a to je u ovom slučaju 2/3-ska većina kad se biraju. Oni nisu za jedan mandat, nisu za jednu Vladu, nisu za jednu stranku i nisu uopće za stranku nego za građane.Prema tome, slažem se i sa ocjenom koju ste sada rekli, ne znam da li sam ja bio precizan, ali slažem se što ste rekli. Hvala."
Reasoning: The Croatian speaker discusses the bodies that oversee all public officials and argues they should require a special two-thirds majority. This concerns the design and oversight of government institutions, so the topic is Government Operations.
Answer: Government Operations

Text: "Hvala lijepo. Dakle, ja nisam zadovoljan odgovorom jer nisam ni dobio odgovor. Pitanje je bilo precizno i kolega nije znao odgovoriti da li ima ili nema. Jer, ako imamo Zakon o policijskim službenicima, kako to da u dva zakona predviđamo da ćemo ga tek donijeti. A ja kažem imamo mi zakon i rekao sam u svojoj diskusiji: "Službeni glasnik"27/04."
Reasoning: The Bosnian speaker complains about not getting an answer on the Law on Police Officers and how it is applied. Policing and criminal-justice legislation falls under Law and Crime.
Answer: Law and Crime

Text: "Zahvaljujem. Zahvalila bih se ministru što je konačno uputio odgovor Agenciji za lijekove i, evo, u ovom odgovoru je naveo da je materijal star šest godina. Dakle, ja imam informaciju da je Agencija za lijekove uputila 10 urgencija, ali, evo, hvala i na odgovoru sad, i nadam se da će problem esencijalne liste biti riješen u što kraćem roku. Hvala lijepo."
Reasoning: The Bosnian speaker thanks the minister for finally responding to the Medicines Agency and discusses a pharmaceuticals matter. Medicines and drug regulation are health-policy issues, so the topic is Health.
Answer: Health

Text: "We all agreed-it was not just Britain-at the time of the Warsaw summit that the European Union and NATO needed to work together to avoid unnecessary duplication. We agreed to co-operate in areas where both could add value but to avoid the need to set up fancy new headquarters and duplicate what was already being done in NATO."
Reasoning: The speech is about the Warsaw summit agreement that the EU and NATO should cooperate and avoid duplication. Relations between international organizations and allied foreign policy fall under International Affairs.
Answer: International Affairs

Text: "Uvažavam to, ali ako se javite na tender Elektroprivrede Republike Srpske, oni kažu - ko da više dobije našu struju. Ne možemo da se hvalimo kako smo pobedili neke koji… znači, mi smo dali najveću cenu pa smo ih pobedili. Pod dva nesporna je činjenica da je zakon stigao juče, počinje da važi maltene sutra i da nije prošao Odbor za evropske integracije i da nema mišljenje Evropske komisije."
Reasoning: The Serbian speaker talks about bidding on a tender from the Republika Srpska electricity utility and the price of electricity. Electricity supply and pricing is an energy issue, so the topic is Energy.
Answer: Energy

Text: "Pa gledajte, kao prvo, moramo znati da može biti i kompletno elektronički digitalni udžbenik i on ima jednaku onda cijenu, odnosno može imati jednaku cijenu kao i ovdje samo govorimo o kombiniranom mješovitom obliku. Znači moramo razlikovati te dvije stvari. Naravno problem PDV-a na elektronička izdanja ukoliko su samo elektronička izdanja to je nešto što se rješava i na razini EU izazvalo je i dosta rasprave. Koliko znam ta tema je još uvijek i tema na, dakle razini EU. I on je nažalost danas taj PDV na elektronička izdanja 25%."
Reasoning: The Croatian speaker discusses electronic and digital textbooks and their pricing relative to combined formats. Textbooks and schooling materials are education-policy matters, so the topic is Education.
Answer: Education

Text: "The hon. Gentleman is absolutely correct. We have previously had a debate on pay. I accept that it is not the dominant issue for members of the armed forces, but we would be kidding ourselves on if we did not accept that it was a major factor in recruitment and retention, as the pay review body's own evidence suggests."
Reasoning: The speaker refers to a previous debate on pay for members of the armed forces. Pay and conditions of the military fall under Defense.
Answer: Defense

Text: "Ja bih samo još jednom ponovio, a ponavljao sam, to sam već jednom rekao, dakle u EU, kad ništa nije bilo zajedničko, bila je zajednička poljoprivredna politika. I danas 60% budžeta Unije ide u poljoprivredu. Ja ne znam, ovo što imamo u ovom zakonu, to je stvarno minimum, minimum nečeg. Sigurno je jedno: da poljoprivrednici neće imati štetu od ovog zakona nego samo korist."
Reasoning: The Bosnian speaker notes the EU's common agricultural policy and that a large share of the EU budget goes to agriculture. This is about agricultural policy, so the topic is Agriculture.
Answer: Agriculture

Text: "My hon. Friend is making a powerful point in support of his new clause, but will he confirm that, because of the way in which it is drafted, nothing in it would restrict prayers to those from the Judaeo-Christian tradition? It only requires that that tradition be kept "in mind". Could not prayers from other religions take place as well?"
Reasoning: The speech concerns a new clause and whether prayers should be restricted to the Judaeo-Christian tradition. Religious freedom and equal treatment are civil-liberties questions, so the topic is Civil Rights.
Answer: Civil Rights

Text: "Hvala kolega Kujundžiću, ma mislim tema je uistinu kompleksna, nije jednostavna. S jedne strane imate velike internetske gigante ako mogu se tako izraziti i ako ću upotrijebiti neku sliku oni su na jednoj barci, ipak sam ja iz Rijeke pa onda, dakle oni su na jednoj barci i ta barka je poprilično nagnuta i s ovim zakonom u stvari mi želimo napraviti, vladajući žele napraviti jednu ravnotežu i to je dobro. Dakle, dobro je da idemo u tom smjeru i sad jednostavno treba vidjeti što sve tu još može se učiniti da se priča ako mogu tako reći uravnoteži."
Reasoning: The Croatian speaker discusses the large internet giants and how to deal with them. The internet and communications technology fall under Technology.
Answer: Technology

Text: "Ovim članom smo predvideli da se stav 1. menja i da glasi: "Ustanove socijalne zaštite osnivaju se radi pomoći države, autonomne pokrajine, lokalne samouprave i drugih pravnih i fizičkih lica, radi ostvarivanja prava građana". Dalji tekst ostaje potpuno isti. Predlažemo da ovaj amandman usvojite jer preciznije definiše ovu materiju i eliminiše nepreciznosti koje su izazvane nekim lošim prevodom koji ste nam ponudili u ovoj raspravi. Zahvaljujem."
Reasoning: The Serbian speaker proposes wording on establishing social-protection institutions to provide state assistance and realize citizens' rights. Social-assistance programs and institutions fall under Social Welfare.
Answer: Social Welfare

Text: "Ja sam uputio dva pitanja Vladi Federacije BiH vezano za zagađenje koje proizvodi "Prevent" u Visokom. Dobio sam odgovor na prvo pitanje od Ministarstva za okoliš s kojim sam dijelom zadovoljan, jer mi nisu odgovorili u potpunosti na pitanje: 'Kako je " Prevent" dobio ekološku dozvolu za rad?' A na drugo pitanje - Zašto ništa godinama nije poduzeto od strane inspekcijskih službi Federacije i Kantona povodom zagađenja koje oni proizvode - nisam dobio odgovor, tako da ću pitanje ponoviti. Hvala."
Reasoning: The Bosnian speaker raises pollution produced by a factory and a response from the Ministry of the Environment. Pollution and environmental protection fall under Environment.
Answer: Environment

Text: "I am disappointed to hear this. There was a huge amount of consultation on the scheme, including with local schoolchildren to let them know the dangers of high-speed trains running through areas. If my hon. and learned Friend would perhaps set out his concerns in more detail, I will of course raise this at my next meeting."
Reasoning: The speaker discusses consultation on a high-speed rail scheme and the dangers of high-speed trains running through populated areas. Railways and transport infrastructure fall under Transportation.
Answer: Transportation

Text: "Thousands of families in Britain are at risk of being pushed into homelessness as a result of this crisis. What urgent steps is the Minister taking to ensure that the most vulnerable will not lose their homes as a result of the covid-19 outbreak, at a time when there is no option to find cheaper accommodation to move to?"
Reasoning: The speaker warns that thousands of families are at risk of being pushed into homelessness and asks what is being done to stop them losing their homes. Homelessness and housing fall under Housing.
Answer: Housing

Text: "Izgleda da se ne dozvoljava ljudima ni reći ono što je činjenica. Znate li ijednu zemlju u okruženju da je ukinula realni platni promet i proviziju po tome da ubire ona, a ne da ubiru komercijalne banke i kroz to plasiraju sredstva našim građanima po kamatama XY, a na sredstva koja građani daju na štednju daju ništa ili daj Bože do 1% godišnje kamate. 89"
Reasoning: The Bosnian speaker objects to abolishing real payment transactions and the commissions charged, arguing commercial banks should collect them. Banking and financial-sector regulation falls under Domestic Commerce.
Answer: Domestic Commerce

Text: "Poštovani potpredsjedniče, koliko ja znam točka dnevnog reda je Konačni prijedlog Zakona o potvrđivanju protokola o pristupanju u sporazum u trgovini između EU i njenih članica s jedne strane i Kolumbije i Perua s druge strane kako bi se znači, omogućilo pristupanje znači, Ekvadora. Kolega Kovač nije uopće u svom govoru o tome govorio. Povreda čl. 238., st. 1., govoriti o temi koja nije predmet rasprave. Cijelo vrijeme je pričao o krizi u kojoj se nalazi EU, o migrantskoj krizi, o situaciji u Njemačkoj, on je još od petka ..."
Reasoning: The Croatian speaker refers to the bill ratifying the protocol on the trade agreement between the EU and Colombia and Peru. Trade agreements and trade policy fall under Foreign Trade.
Answer: Foreign Trade

Text: "Members on both side of the House want strong wage increases for those at the bottom end, whatever sector they are in. Will the Chief Secretary tell us what our new national living wage will do to the incomes of those at the bottom end, and will she confirm that it will give us one of the strongest minimum wages in the world?"
Reasoning: The speaker asks what the new national living wage will do to the incomes of low-paid workers across sectors. Wages and employment conditions fall under Labor.
Answer: Labor

Text: "Evo, gospođa ministrica je rekla u svom izlaganju jednu netočnost. Nismo se mogli domoći zemljišta. Međutim, evo ovu vašu tvrdnju demantira činjenica, konkretan slučaj unatoč pa i to je netočna tvrdnja da se država je li nije mogla domoći zemljišta. Kad evo, konkretno u gradu Zadru upravo je u tijeku prodaja državnog zemljišta konkretno kroz Hrvatske šume, gotovo u centru grada. A taj teren, to područje i sa parkom, moglo se upravo iskoristiti u ovu svrhu ili darovati ili dati upravo za namjene slične ili nekakve javne potrebe, konkretno gradu Zadru."
Reasoning: The Croatian speaker disputes a minister's claim about the state being unable to acquire land. Management and acquisition of land falls under Public Lands.
Answer: Public Lands

Text: "What is the option for that 19-year-old and so many other similar cases? Where does she go-should she get a boat across to Greece and try to apply there? The Dublin III arrangements are not working for people arriving in Greece and Italy. There are huge numbers of examples of that. What does the Minister say to that 19-year-old?"
Reasoning: The speaker describes a young asylum seeker, a boat to Greece, and the failing Dublin III arrangements for people arriving. Asylum and refugees fall under Immigration.
Answer: Immigration

Text: "I was not so much asking as supporting the noble Lord, Lord Carlile, in his earlier suggestion that there should be consultation regarding works of art and works of historic value in Northern Ireland. I simply referred to the amendment suggesting that those organisations may not be the totality of those who would have views on the points he made."
Reasoning: The speaker supports consultation regarding works of art and works of historic value in Northern Ireland. Arts and heritage fall under Culture.
Answer: Culture

Text: "Pa, ne, ali meni smeta. Izvinite, ali ja moram da kažem da meni smeta da ovde gomila ljudi razgovara o potpuno drugim temama. Zbog čega smo se ovde našli? (Zoran Živković: To nije gomila ljudi, to su poslanici.) To su ljudi. Poslanici su ljudi, gospodine. (Marko Đurišić: Kako vi nas ne šikanirate? Date nam rok od tri dana…)"
Reasoning: The Serbian speaker complains that a crowd of people is discussing entirely unrelated topics and questions why they are gathered. This is procedural griping not tied to any policy area, so the topic is Other.
Answer: Other"""

CLOSING = """Now classify the following parliamentary speech into exactly one CAP topic from the list above. First give your reasoning in 1-2 sentences, then give your final classification on a new line in exactly this format: 
 Answer: <one of the topics listed above>"""

CATEGORIES = ['Macroeconomics', 'Civil Rights', 'Health', 'Agriculture', 'Labor', 'Education', 'Environment', 'Energy', 'Immigration', 'Transportation', 'Law and Crime', 'Social Welfare', 'Housing', 'Domestic Commerce', 'Defense', 'Technology', 'Foreign Trade', 'International Affairs', 'Government Operations', 'Public Lands', 'Culture', 'Other']


def build_prompt(window):
    parts = [PERSONA_AND_DEFS, "Here are some examples:\n\n" + EXAMPLES_TEXT]
    if window:
        window_text = "\n\n".join(f'Text: "{t}"\nAnswer: {l}' for t, l in window)
        parts.append("Here is a record of recent classifications:\n\n" + window_text)
    parts.append(CLOSING)
    return "\n\n".join(parts)


# helper

def parse_label(response):
    if "Answer:" not in response:
        return -1
    seg = response.split("Answer:")[-1].lower()
    for lab in sorted(CATEGORIES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(lab.lower()) + r"\b", seg):
            return lab
    for lab in sorted(CATEGORIES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(lab.lower()) + r"\b", response.lower()):
            return lab
    return -1


def classify(system_prompt, text):
    # gpt-5.5/gpt-5.4-mini are reasoning models: they reject temperature/top_p/
    # frequency_penalty/presence_penalty entirely (400 "Unsupported value ... only
    # the default (1) is supported") -- confirmed via a live diagnostic call. Do NOT
    # pass those params here, unlike the DeepInfra (mistral/gemma/llama) scripts.
    response = client.chat.completions.create(
        model=MODEL_STRING,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f'Sentence: "{text}"\n\nClassification:'},
        ],
    )
    return response.choices[0].message.content.strip()


def safe_classify(system_prompt, text):
    """Auth/quota/model errors raise (halts the sequence -- a gap in the
    window would corrupt every subsequent position); any other transient
    error returns "" and is counted as unparseable."""
    try:
        return classify(system_prompt, text)
    except Exception as e:
        msg = str(e).lower()
        fatal_markers = (
        "authenticat",
        "invalid_api_key",
        "insufficient_quota",
        "exceeded your current quota",
        "billing",
        "no such model",
        "does not exist",
        "model_not_found",
        "401",
        "account is not active",
        "unsupported_value",
        "does not support",
        )
        if any(m in msg for m in fatal_markers):
            raise
        return ""


# sequential run -- one call at a time, window updated after each prediction

window = deque(maxlen=WINDOW_SIZE)
rows = []
t0 = time.time()
for _, row in tqdm(data.iterrows(), total=len(data)):
    system_prompt = build_prompt(list(window))
    raw_response = safe_classify(system_prompt, row["text"])
    predicted = parse_label(raw_response)
    regime = "full" if len(window) >= WINDOW_SIZE else "warmup"
    rows.append({
        "doc_id": row["doc_id"], "seq_position": int(row["seq_position"]), "text": row["text"],
        "true_label": row["label_main"], "predicted": predicted,
        "raw_response": raw_response, "window_regime": regime,
    })
    # window filled with the model's OWN predictions, not gold (R6/D5)
    window.append((row["text"], predicted if predicted != -1 else "unparseable"))
total_time = time.time() - t0
print(f"\nDone in {int(total_time // 60)}m{int(total_time % 60):02d}s")

results_df = pd.DataFrame(rows)
results_df.to_csv(f"{RESULTS_DIR}/{TASK}_{MODEL_TAG}_test3_{CONDITION}.csv", index=False)


def _metrics_slice(df_slice):
    valid = df_slice[df_slice["predicted"] != -1]
    n_invalid = int((df_slice["predicted"] == -1).sum())
    if len(valid) == 0:
        return {"macro_f1": None, "n_valid": 0, "n_invalid": n_invalid}
    macro_f1 = f1_score(valid["true_label"], valid["predicted"], labels=CATEGORIES, average="macro", zero_division=0)
    return {"macro_f1": round(float(macro_f1), 4), "n_valid": int(len(valid)), "n_invalid": n_invalid}


metrics = {
    "task": TASK, "model": MODEL_STRING, "condition": CONDITION,
    "category_order": CATEGORY_ORDER,
    "wall_clock_sec": round(total_time, 1),
    "full_sequence": _metrics_slice(results_df),
    "warmup_only": _metrics_slice(results_df[results_df["window_regime"] == "warmup"]),
    "window_full_only": _metrics_slice(results_df[results_df["window_regime"] == "full"]),
}

print(f"\n=== gpt-mini t_cap, Test 3 (extended) ===")
print(metrics)

with open(f"{RESULTS_DIR}/{TASK}_{MODEL_TAG}_test3_{CONDITION}.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved to", RESULTS_DIR)
