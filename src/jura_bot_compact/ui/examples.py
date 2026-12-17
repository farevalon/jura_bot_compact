"""The pool of example cases on the start screen: 15 cases in English and German, three shown at random.

A new pick is made for every new session, so each restart shows other examples. The cases cover the
characteristics of § 1 AGG, work and everyday business (§ 19 AGG), dates for the time limits and salaries for
the compensation frame, so the examples also show what the tools can do.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

SHOWN = 3


@dataclass(frozen=True)
class Example:
    icon: str
    label: dict[str, str]  # language -> short label for the pill
    text: dict[str, str]  # language -> the case


def _ex(icon: str, label_en: str, label_de: str, text_en: str, text_de: str) -> Example:
    return Example(f":material/{icon}:", {"en": label_en, "de": label_de}, {"en": text_en, "de": text_de})


POOL: tuple[Example, ...] = (
    _ex(
        "work", "Age limit in a job ad", "Altersgrenze in Stellenanzeige",
        "A job ad asked for applicants 'between 25 and 35'. I am 52 and was rejected on 2026-03-02. Is this "
        "discrimination, how much compensation is possible with a salary of 4,000 euros, and until when must I "
        "claim?",
        "Eine Stellenanzeige suchte Bewerber „zwischen 25 und 35“. Ich bin 52 und wurde am 02.03.2026 abgelehnt. "
        "Ist das Diskriminierung, wie viel Entschädigung ist bei 4.000 Euro Gehalt möglich, und bis wann muss ich "
        "das geltend machen?",
    ),
    _ex(
        "home", "Flat refused because of origin", "Wohnung wegen Herkunft verweigert",
        "A landlord with 40 flats rejected my application and said on the phone that he does not rent to "
        "foreigners. What claims do I have?",
        "Ein Vermieter mit 40 Wohnungen hat meine Bewerbung abgelehnt und am Telefon gesagt, er vermiete nicht an "
        "Ausländer. Welche Ansprüche habe ich?",
    ),
    _ex(
        "accessible", "Wheelchair user at a gym", "Rollstuhl im Fitnessstudio",
        "A gym refused me a membership because I use a wheelchair, saying the insurance would not cover it. Can I "
        "do something about it?",
        "Ein Fitnessstudio hat mir die Mitgliedschaft verweigert, weil ich Rollstuhl fahre; die Versicherung "
        "decke das nicht ab. Kann ich etwas dagegen tun?",
    ),
    _ex(
        "pregnant_woman", "Dismissed after pregnancy news", "Kündigung nach Schwangerschaft",
        "I told my employer on 2026-05-04 that I am pregnant and was dismissed two weeks later during probation. "
        "I earn 3,200 euros gross a month. What can I do and by when?",
        "Ich habe meinem Arbeitgeber am 04.05.2026 mitgeteilt, dass ich schwanger bin, und wurde zwei Wochen "
        "später in der Probezeit gekündigt. Ich verdiene 3.200 Euro brutto im Monat. Was kann ich tun und bis "
        "wann?",
    ),
    _ex(
        "mosque", "Headscarf at a job interview", "Kopftuch im Vorstellungsgespräch",
        "At a job interview for an office job I was told that a headscarf does not fit the company's image. I was "
        "rejected the next day. Is that allowed?",
        "Im Vorstellungsgespräch für eine Bürostelle hieß es, ein Kopftuch passe nicht zum Image der Firma. Am "
        "nächsten Tag kam die Absage. Ist das erlaubt?",
    ),
    _ex(
        "nightlife", "Turned away at a club", "Abgewiesen an der Clubtür",
        "The bouncer at a club let my white friends in but told me and my Black friend that the club was full. "
        "This happened on 2026-06-13. Can we claim compensation?",
        "Der Türsteher eines Clubs ließ meine weißen Freunde hinein, sagte aber mir und meinem Schwarzen Freund, "
        "der Club sei voll. Das war am 13.06.2026. Können wir Entschädigung verlangen?",
    ),
    _ex(
        "payments", "Lower pay than male colleagues", "Weniger Lohn als Kollegen",
        "I found out that my male colleagues in the same position earn about 600 euros more per month than my "
        "3,500 euros. What are my rights?",
        "Ich habe erfahren, dass meine männlichen Kollegen in derselben Position rund 600 Euro mehr im Monat "
        "verdienen als meine 3.500 Euro. Welche Rechte habe ich?",
    ),
    _ex(
        "transgender", "Trans employee and the changing room",
        "Trans Beschäftigte und Umkleide",
        "I am a trans woman. My employer insists that I use the men's changing room and keeps using my old name "
        "in emails. Is this discrimination under the AGG?",
        "Ich bin eine trans Frau. Mein Arbeitgeber besteht darauf, dass ich die Männerumkleide nutze, und "
        "verwendet in E-Mails weiter meinen alten Namen. Ist das Diskriminierung nach dem AGG?",
    ),
    _ex(
        "elderly", "Loan refused because of age", "Kredit wegen Alter abgelehnt",
        "My bank refused me a small consumer loan only because I am 71, although my pension is secure. Is that "
        "covered by the AGG?",
        "Meine Bank hat mir einen kleinen Verbraucherkredit nur verweigert, weil ich 71 bin, obwohl meine Rente "
        "sicher ist. Fällt das unter das AGG?",
    ),
    _ex(
        "diversity_3", "Harassed by a team leader", "Belästigung durch Teamleiter",
        "My team leader makes jokes about my sexual orientation in team meetings. I complained to HR on "
        "2026-04-20 and nothing happened. What can I demand from my employer?",
        "Mein Teamleiter macht in Teambesprechungen Witze über meine sexuelle Orientierung. Ich habe mich am "
        "20.04.2026 bei der Personalabteilung beschwert, und nichts ist passiert. Was kann ich vom Arbeitgeber "
        "verlangen?",
    ),
    _ex(
        "badge", "Name-based rejection", "Absage wegen des Namens",
        "I sent the same CV twice, once with my Turkish name and once with a German name. Only the German name was "
        "invited to an interview. Rejection came on 2026-02-10. Can I use this as evidence?",
        "Ich habe denselben Lebenslauf zweimal geschickt, einmal mit meinem türkischen und einmal mit einem "
        "deutschen Namen. Nur der deutsche Name wurde eingeladen. Die Absage kam am 10.02.2026. Kann ich das als "
        "Beweis nutzen?",
    ),
    _ex(
        "hearing", "Deaf applicant not invited", "Gehörlose Bewerberin nicht eingeladen",
        "I am deaf and applied to a public employer, mentioning my severe disability. I was not invited to an "
        "interview, and I earn 2,900 euros a month in my current job. Is that a breach of the law?",
        "Ich bin gehörlos und habe mich bei einem öffentlichen Arbeitgeber beworben und meine Schwerbehinderung "
        "angegeben. Ich wurde nicht eingeladen; in meiner jetzigen Stelle verdiene ich 2.900 Euro im Monat. Ist "
        "das ein Rechtsverstoß?",
    ),
    _ex(
        "restaurant", "Refused service in a restaurant", "Im Restaurant nicht bedient",
        "A waiter refused to serve my wife and me and said 'people like you' should eat elsewhere. We are a "
        "Roma family. What can we do?",
        "Ein Kellner weigerte sich, meine Frau und mich zu bedienen, und sagte, „Leute wie ihr“ sollten woanders "
        "essen. Wir sind eine Roma-Familie. Was können wir tun?",
    ),
    _ex(
        "church", "Church employer and religion", "Kirchlicher Arbeitgeber und Religion",
        "A hospital run by the church rejected me as a nurse because I left the church. I earned 3,600 euros a "
        "month in my last job. Can the church employer do that?",
        "Ein kirchliches Krankenhaus hat mich als Pflegekraft abgelehnt, weil ich aus der Kirche ausgetreten "
        "bin. In meiner letzten Stelle verdiente ich 3.600 Euro im Monat. Darf der kirchliche Arbeitgeber das?",
    ),
    _ex(
        "health_and_safety", "Insurance with a higher premium", "Versicherung mit höherem Beitrag",
        "An insurer offered me a private liability insurance only at a higher premium because of my chronic "
        "illness. Is the insurer allowed to do that under the AGG?",
        "Eine Versicherung bot mir eine private Haftpflichtversicherung wegen meiner chronischen Erkrankung nur "
        "mit höherem Beitrag an. Darf die Versicherung das nach dem AGG?",
    ),
)  # fmt: skip


def pick(n: int = SHOWN, rng: random.Random | None = None) -> list[int]:
    """Indexes of `n` different examples of the pool, at random."""
    return (rng or random).sample(range(len(POOL)), n)
