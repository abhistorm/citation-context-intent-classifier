"""Synthetic citation-context generation.

IMPORTANT: every sentence here is synthetic, produced by a template/grammar
system. No real papers, authors or citations are used. Author placeholders
such as ``[12]`` or ``(Author et al., YEAR)`` are generic markers.

Design for honest generalisation measurement
--------------------------------------------
* ``train`` / ``val`` / ``test`` use the *training* templates and *training*
  domains (the test split is stratified and disjoint by example).
* ``held_template`` uses templates that never occur in training, in training
  domains. It measures phrasing generalisation.
* ``held_domain`` uses training templates in domains whose topic vocabulary
  never occurs in training. It measures domain generalisation.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import random, re
from collections import Counter

LABELS = ["background", "method_use", "comparison", "critique", "result_support", "future_work"]
LABEL_DESCRIPTIONS = {
    "background": "Sets context / prior knowledge without using or judging the cited work.",
    "method_use": "The citing paper adopts the cited method, tool, dataset or protocol.",
    "comparison": "Explicitly contrasts the citing work/results with the cited work.",
    "critique": "Points out a limitation, flaw, gap or failure of the cited work.",
    "result_support": "Cited findings corroborate / are consistent with the present results.",
    "future_work": "Cited work motivates a direction left for subsequent research.",
}

# Each domain: topics, methods, metrics, phenomena. Held-out domains are
# deliberately absent from training so their vocabulary is unseen.
DOMAINS = {
    "oncology": dict(topics=["tumour heterogeneity","immunotherapy response","circulating tumour DNA","radiotherapy resistance"],
        methods=["single-cell sequencing","a Cox proportional hazards model","tumour organoid culture","immunohistochemistry scoring"],
        metrics=["progression-free survival","objective response rate","overall survival","area under the ROC curve"],
        phenomena=["clonal evolution","immune evasion","metastatic spread","treatment resistance"]),
    "climate_science": dict(topics=["monsoon variability","permafrost thaw","ocean heat uptake","extreme rainfall"],
        methods=["a coupled climate model","satellite altimetry","paleoclimate reconstruction","ensemble forecasting"],
        metrics=["root-mean-square error","temperature anomaly","precipitation bias","sea-level rise rate"],
        phenomena=["carbon feedback","atmospheric blocking","ice-albedo feedback","drought persistence"]),
    "robotics": dict(topics=["simultaneous localisation and mapping","grasp planning","legged locomotion","human-robot handover"],
        methods=["model predictive control","visual-inertial odometry","reinforcement learning","force-torque sensing"],
        metrics=["trajectory error","grasp success rate","energy per metre","task completion time"],
        phenomena=["sensor drift","contact instability","occlusion","actuator backlash"]),
    "linguistics": dict(topics=["code-switching","vowel harmony","syntactic priming","tone sandhi"],
        methods=["corpus annotation","forced alignment","a mixed-effects model","elicitation experiments"],
        metrics=["inter-annotator agreement","word error rate","reaction time","classification accuracy"],
        phenomena=["language attrition","prosodic lengthening","lexical borrowing","dialect levelling"]),
    "materials": dict(topics=["perovskite stability","solid-state electrolytes","high-entropy alloys","graphene defects"],
        methods=["density functional theory","X-ray diffraction","electrochemical impedance spectroscopy","molecular dynamics"],
        metrics=["ionic conductivity","fracture toughness","power conversion efficiency","cycle retention"],
        phenomena=["grain-boundary segregation","phase separation","thermal degradation","dendrite growth"]),
    "epidemiology": dict(topics=["vaccine hesitancy","wastewater surveillance","contact tracing","antimicrobial resistance"],
        methods=["a compartmental transmission model","seroprevalence sampling","genomic surveillance","propensity score matching"],
        metrics=["effective reproduction number","attack rate","hospitalisation rate","sensitivity"],
        phenomena=["superspreading","waning immunity","seasonal forcing","reporting delay"]),
    "astrophysics": dict(topics=["exoplanet atmospheres","gravitational microlensing","galaxy rotation curves","fast radio bursts"],
        methods=["transit photometry","radial velocity measurement","N-body simulation","Bayesian inference"],
        metrics=["signal-to-noise ratio","orbital period","metallicity","dispersion measure"],
        phenomena=["stellar activity","dark matter halos","accretion variability","gravitational lensing"]),
    "agriculture": dict(topics=["drought-tolerant maize","soil microbiome diversity","precision irrigation","pollinator decline"],
        methods=["remote sensing","randomised field trials","genome-wide association","soil moisture probes"],
        metrics=["grain yield","water-use efficiency","nitrogen uptake","germination rate"],
        phenomena=["heat stress","soil salinisation","pest outbreaks","nutrient leaching"]),
}
HELDOUT_DOMAINS = {
    "neuroscience": dict(topics=["synaptic plasticity","cortical oscillations","memory consolidation","dopaminergic signalling"],
        methods=["two-photon imaging","patch-clamp recording","optogenetic stimulation","electroencephalography"],
        metrics=["spike rate","theta power","recall accuracy","synaptic strength"],
        phenomena=["long-term potentiation","neural fatigue","oscillatory coupling","synaptic pruning"]),
    "oceanography": dict(topics=["deep-sea hydrothermal vents","phytoplankton blooms","tidal mixing","coral bleaching"],
        methods=["autonomous underwater vehicles","sediment core analysis","acoustic tomography","biogeochemical profiling"],
        metrics=["chlorophyll concentration","dissolved oxygen","current velocity","pH anomaly"],
        phenomena=["upwelling","thermohaline circulation","ocean acidification","eddy shedding"]),
}
ALL_DOMAINS = {**DOMAINS, **HELDOUT_DOMAINS}
SECTIONS = ["Introduction","Related Work","Methods","Results","Discussion","Conclusion"]
# Section is correlated with intent but far from deterministic (noise is added).
SECTION_PREFS = {
    "background": ["Introduction","Related Work","Introduction","Related Work","Discussion"],
    "method_use": ["Methods","Methods","Methods","Results","Introduction"],
    "comparison": ["Results","Discussion","Results","Discussion","Related Work"],
    "critique": ["Related Work","Discussion","Introduction","Discussion","Results"],
    "result_support": ["Results","Discussion","Results","Discussion","Conclusion"],
    "future_work": ["Conclusion","Discussion","Conclusion","Discussion","Introduction"],
}

# Templates use slots: {cite} {topic} {method} {metric} {phenomenon} {value}
# Training templates and held-out templates are disjoint sets.
TRAIN_TEMPLATES = {
 "background": [
  "{cite} established that {phenomenon} plays a central role in {topic}.",
  "It is well known that {topic} is shaped by {phenomenon} {cite}.",
  "Early work on {topic} focused largely on {phenomenon} {cite}.",
  "The literature on {topic} has grown rapidly over the past decade {cite}.",
  "{cite} provided a comprehensive overview of {topic} and its open questions.",
  "Previous studies have documented the importance of {phenomenon} for {topic} {cite}.",
  "Research into {topic} dates back to the foundational analysis of {cite}.",
  "A substantial body of work examines how {phenomenon} affects {topic} {cite}.",
  "{cite} described the basic mechanisms underlying {phenomenon} in {topic}.",
  "The study of {topic} sits at the intersection of several disciplines {cite}.",
  "Prior research has characterised {phenomenon} across a range of settings {cite}.",
  "Interest in {topic} was originally motivated by observations of {phenomenon} {cite}.",
 ],
 "method_use": [
  "We adopt the approach of {cite} and apply {method} to {topic}.",
  "Following {cite}, we use {method} to quantify {metric}.",
  "Our pipeline implements the protocol introduced by {cite} for {topic}.",
  "We employ {method} as described in {cite}, with minor modifications.",
  "The analysis was performed using {method} following the procedure of {cite}.",
  "We build directly on the framework of {cite}, extending {method} to {topic}.",
  "Data were processed with the toolkit released by {cite} for {topic}.",
  "As in {cite}, {metric} was estimated using {method}.",
  "We replicate the experimental design of {cite} and measure {metric}.",
  "The model architecture follows {cite}, adapted here for {topic}.",
  "We use the benchmark and evaluation protocol proposed by {cite}.",
  "Samples were prepared according to the method of {cite} before {method}.",
 ],
 "comparison": [
  "Our approach improves {metric} by {value} compared with {cite}.",
  "In contrast to {cite}, we observe a stronger effect of {phenomenon}.",
  "Unlike the results reported by {cite}, our estimates of {metric} remain stable.",
  "We outperform the baseline of {cite} on {metric} across all settings.",
  "Compared with {cite}, the present method requires far less calibration data.",
  "Our findings differ from those of {cite} in the magnitude of {phenomenon}.",
  "Whereas {cite} reported declining {metric}, we find the opposite trend.",
  "The proposed system achieves higher {metric} than the method of {cite}.",
  "Relative to {cite}, our analysis covers a broader range of {topic}.",
  "Our error rates are lower than those obtained by {cite} using {method}.",
  "In comparison with {cite}, we treat {phenomenon} explicitly rather than as noise.",
  "The gain over {cite} is largest when {phenomenon} is most pronounced.",
 ],
 "critique": [
  "However, {cite} did not account for {phenomenon}, which limits their conclusions.",
  "A key limitation of {cite} is the small sample used to study {topic}.",
  "The approach of {cite} fails when {phenomenon} becomes dominant.",
  "{cite} overlooks the role of {phenomenon} in {topic}.",
  "Unfortunately, the evaluation in {cite} does not measure {metric} directly.",
  "The claims of {cite} rest on assumptions that rarely hold for {topic}.",
  "Despite its influence, {cite} provides no uncertainty estimates for {metric}.",
  "One weakness of {cite} is that {method} was validated on a single site.",
  "{cite} suffers from confounding between {phenomenon} and {metric}.",
  "The method of {cite} is computationally prohibitive for large studies of {topic}.",
  "It remains unclear whether the results of {cite} generalise beyond {topic}.",
  "A drawback of {cite} is the absence of any ablation for {phenomenon}.",
 ],
 "result_support": [
  "Our results are consistent with {cite}, who reported similar {metric}.",
  "This finding corroborates the earlier observation of {cite} regarding {phenomenon}.",
  "In agreement with {cite}, we find that {phenomenon} increases {metric}.",
  "The pattern we observe supports the hypothesis advanced by {cite}.",
  "Similar effects were reported by {cite} in an independent study of {topic}.",
  "Our estimates align closely with those of {cite} for {metric}.",
  "This confirms the prediction of {cite} that {phenomenon} drives {topic}.",
  "Consistent with {cite}, {metric} improves as {phenomenon} is reduced.",
  "The present data reinforce the conclusions drawn by {cite}.",
  "We reproduce the central finding of {cite} on {topic}.",
  "As reported by {cite}, we also observe a clear link between {phenomenon} and {metric}.",
  "These observations echo the evidence presented in {cite}.",
 ],
 "future_work": [
  "Future work should extend the framework of {cite} to larger studies of {topic}.",
  "It would be valuable to revisit {cite} with modern {method} in future research.",
  "An important direction, following {cite}, is to model {phenomenon} explicitly.",
  "Subsequent studies could build on {cite} by measuring {metric} longitudinally.",
  "We leave a fuller treatment of {phenomenon}, raised by {cite}, for future work.",
  "Future research inspired by {cite} should examine {topic} in other populations.",
  "Extending {cite} to account for {phenomenon} remains an open challenge.",
  "In future, combining our approach with {cite} may improve {metric}.",
  "A promising avenue is to generalise the method of {cite} beyond {topic}.",
  "Further investigation, as suggested by {cite}, is needed on {phenomenon}.",
  "Next steps include validating the ideas of {cite} using {method}.",
  "We hope this work motivates follow-up studies building on {cite}.",
 ],
}
HELDOUT_TEMPLATES = {
 "background": [
  "Scholars have long recognised {phenomenon} as a defining feature of {topic} in prior research {cite}.",
  "The origins of {topic} research lie in descriptive accounts such as {cite}.",
  "Textbooks routinely cite {cite} when introducing {phenomenon}.",
  "For decades, {topic} was understood primarily through the lens of {cite}.",
  "{cite} is frequently referenced as a starting point for newcomers to {topic}.",
  "Historical surveys of {topic} invariably mention the contribution of {cite}.",
 ],
 "method_use": [
  "All measurements were obtained following the instrument configuration of {cite}.",
  "We borrowed the annotation scheme from {cite} without alteration.",
  "Preprocessing mirrors the recipe in {cite}, substituting {method} where needed.",
  "The estimator implemented here is the one derived in {cite}.",
  "Following the recipe of {cite}, each trial was scored for {metric}.",
  "Our code reuses the reference implementation accompanying {cite}.",
 ],
 "comparison": [
  "Compared with {cite}, set side by side, the present numbers look markedly more favourable.",
  "The gap between our {metric} and that in {cite} widens under stress.",
  "Readers will notice our curves sit well above those plotted in {cite}.",
  "Where {cite} needed weeks, the present pipeline finishes in hours.",
  "Side by side, our estimates and those of {cite} tell different stories.",
  "Benchmarked head to head, we edge out {cite} on every split.",
 ],
 "critique": [
  "Regrettably, {cite} never tests the regime where {phenomenon} dominates.",
  "The evidence in {cite} is thinner than its confident tone suggests.",
  "Readers should treat the headline number in {cite} with caution, a limitation rarely noted.",
  "A blind spot in {cite} is the unexamined influence of {phenomenon}.",
  "The design in {cite} cannot separate cause from correlation in {topic}.",
  "Much of the apparent effect in {cite} may be an artefact of {method}.",
 ],
 "result_support": [
  "Independent evidence from {cite} is consistent with ours and points the same way.",
  "The agreement with {cite} gives us confidence in the {metric} estimates.",
  "What we see here mirrors, almost exactly, the pattern in {cite}.",
  "Two unrelated datasets, ours and that of {cite}, converge on {phenomenon}.",
  "The sign and size of the effect match the report in {cite}.",
  "Nothing in our data contradicts the account given by {cite}; quite the reverse.",
 ],
 "future_work": [
  "Future work, as a natural sequel to {cite}, would test {phenomenon} at scale.",
  "One day, the programme sketched in {cite} deserves a proper trial.",
  "Whoever picks up the thread from {cite} should start with {metric}.",
  "The questions {cite} left hanging still await an answer.",
  "A longer horizon study, in the spirit of {cite}, is overdue.",
  "There is room, beyond {cite}, for a theory of {phenomenon} in {topic}.",
 ],
}
# Neutral / mildly misleading distractor clauses appended with some probability.
# Cross-cue distractor clauses: real citation sentences often mix signals
# (e.g. a method-use sentence that also contrasts with earlier work). These
# make the task non-trivial and prevent a cue word alone deciding the label.
CROSS_CUE = [
 " Unlike earlier descriptive accounts, the emphasis here is empirical.",
 " Future extensions are noted at the end of the paper.",
 " The comparison set is described in the appendix.",
 " Known limitations of the data are acknowledged by the authors.",
 " Consistent with standard practice, uncertainty is reported throughout.",
 " The method details follow the supplementary protocol.",
]
SYNONYMS = {
 "improves":"enhances","improve":"enhance","consistent":"compatible",
 "limitation":"shortcoming","adopt":"take up","employ":"utilise",
 "previous":"earlier","prior":"earlier","future":"forthcoming",
 "compared":"benchmarked","outperform":"surpass","fails":"breaks down",
 "supports":"backs","corroborates":"confirms","overview":"survey",
 "framework":"approach","approach":"strategy","results":"findings",
 "findings":"results","study":"investigation","studies":"investigations",
}
DISTRACTORS = [
 " The broader context is reviewed elsewhere.",
 " Details are given in the supplement.",
 " This point is revisited in the discussion.",
 " The dataset is publicly available.",
 " Statistical details follow standard practice.",
 " The effect was robust to alternative specifications.",
 " Sample sizes varied across sites.",
 " All analyses were preregistered.",
]
CITE_FORMS = ["[{n}]", "({name} et al., {year})", "[{n},{m}]", "({name} & {name2}, {year})"]
NAMES = ["Alvarez","Chen","Okafor","Novak","Patel","Garcia","Kim","Haddad","Ivanov","Meyer","Singh","Larsen","Costa","Weber","Nakamura","Osei"]

@dataclass
class CitationExample:
    text: str
    label: str
    domain: str
    section: str
    position: float          # relative position in the paper, 0..1
    template_id: str
    split: str
    def to_dict(self): return asdict(self)

def _cite(rng):
    form = rng.choice(CITE_FORMS)
    return form.format(n=rng.randint(1,180), m=rng.randint(1,180),
                       name=rng.choice(NAMES), name2=rng.choice(NAMES),
                       year=rng.randint(1998,2025))

def _render(template, domain, rng):
    d = ALL_DOMAINS[domain]
    return template.format(cite=_cite(rng), topic=rng.choice(d["topics"]),
        method=rng.choice(d["methods"]), metric=rng.choice(d["metrics"]),
        phenomenon=rng.choice(d["phenomena"]),
        value=f"{rng.randint(2,48)}%")

def _make(label, domain, templates, split, rng, prefix):
    idx = rng.randrange(len(templates))
    text = _render(templates[idx], domain, rng)
    if rng.random() < 0.35:
        text += rng.choice(DISTRACTORS)
    if rng.random() < 0.30:
        text += rng.choice(CROSS_CUE)
    # Lexical variation: synonym substitution so the model cannot rely on a
    # single surface form of each cue.
    words = text.split(" ")
    words = [SYNONYMS.get(w.strip(".,").lower(), w) if rng.random() < 0.35 else w
             for w in words]
    text = " ".join(words)
    # Word dropout: mimics terse / elliptical citation phrasing and stops any
    # single token from being a perfect label signature.
    toks = text.split(" ")
    toks = [t for i, t in enumerate(toks) if i == 0 or "[" in t or "(" in t or "&" in t or t.strip(".,)") in {"et","al"} or any(ch.isdigit() for ch in t) or rng.random() > 0.08]
    text = " ".join(toks)
    # Section: mostly the preferred set, sometimes uniform (label noise for
    # the position feature, so it cannot solve the task alone).
    if rng.random() < 0.75:
        section = rng.choice(SECTION_PREFS[label])
    else:
        section = rng.choice(SECTIONS)
    base = {"Introduction":0.08,"Related Work":0.22,"Methods":0.42,
            "Results":0.62,"Discussion":0.80,"Conclusion":0.95}[section]
    position = min(0.99, max(0.01, base + rng.gauss(0, 0.07)))
    return CitationExample(text=text, label=label, domain=domain, section=section,
                           position=round(position,4),
                           template_id=f"{prefix}:{label}:{idx}", split=split)

def generate_dataset(seed=42, n_train_per_class=600, n_val_per_class=100,
                     n_test_per_class=150, n_held_template_per_class=150,
                     n_held_domain_per_class=150):
    """Return dict split -> list[CitationExample]. Deterministic given seed."""
    rng = random.Random(seed)
    train_domains = list(DOMAINS); held_domains = list(HELDOUT_DOMAINS)
    out = {k: [] for k in ["train","val","test","held_template","held_domain"]}
    plan = [("train", n_train_per_class, TRAIN_TEMPLATES, train_domains, "train"),
            ("val", n_val_per_class, TRAIN_TEMPLATES, train_domains, "train"),
            ("test", n_test_per_class, TRAIN_TEMPLATES, train_domains, "train"),
            ("held_template", n_held_template_per_class, HELDOUT_TEMPLATES, train_domains, "held"),
            ("held_domain", n_held_domain_per_class, TRAIN_TEMPLATES, held_domains, "train")]
    for split, per_class, templates, domains, prefix in plan:
        for label in LABELS:
            for _ in range(per_class):
                out[split].append(_make(label, rng.choice(domains),
                                        templates[label], split, rng, prefix))
        rng.shuffle(out[split])
    return out

def label_counts(examples):
    return dict(Counter(e.label for e in examples))

def normalise_text(text):
    """Lowercase; replace citation markers/numbers with generic tokens so the
    model cannot memorise specific citation ids or years."""
    t = text.lower()
    t = re.sub(r"\[\d+(?:,\d+)*\]", " cite ", t)
    t = re.sub(r"\([a-z]+(?: et al\.| & [a-z]+)?, \d{4}\)", " cite ", t)
    t = re.sub(r"\d+(?:\.\d+)?%?", " num ", t)
    t = re.sub(r"[^a-z ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()
