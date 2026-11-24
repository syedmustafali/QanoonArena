"""Builds contrib/G25.jsonl (Step 1 test conversations for group G25).

Run from the repo root:  python contrib/build_g25.py
Then check:               python -m harness.validate_sessions contrib/G25.jsonl --contrib
"""
import json
from pathlib import Path

G = "G25"


def gold(answer, kws, cites, ev, mem=False, dep=None, abstain=False):
    return {"answer": answer, "answer_keywords": kws, "citations": cites, "exact_version": False,
            "abstain": abstain, "memory_dependent": mem, "depends_on_turns": dep or [], "as_of": None,
            "evidence": [{"doc_id": d, "quote": q} for d, q in ev]}


def u(text, g=None):
    return {"user": text, "gold": g}


def S(n, typ, turns):
    return {"session_id": f"{G}-{typ}-{n:02d}", "type": typ, "author": G, "turns": turns}


sessions = [
    # ---------------- T1: statute questions
    S(1, "T1", [u(
        "What is the maximum prison sentence for cheating and dishonestly inducing someone to deliver property "
        "under the Pakistan Penal Code, 1860, and which section provides it?",
        gold("Section 420 of the Pakistan Penal Code, 1860 punishes cheating and dishonestly inducing delivery of "
             "property with imprisonment of either description for up to seven years, and also fine.",
             ["420", "seven years|7 years"], ["PPC-420"],
             [("PPC-420", "shall be punished with imprisonment of either description for a term which may extend "
                          "to seven years, and shall also be liable to fine")]))]),
    S(2, "T1", [u(
        "Which section of the Contract Act, 1872 allows bankers and wharfingers to keep goods bailed to them as "
        "security for a general balance of account?",
        gold("Section 171 of the Contract Act, 1872 (general lien of bankers, factors, wharfingers, attorneys and "
             "policy brokers) lets them retain goods bailed to them as security for a general balance of account, "
             "unless there is a contract to the contrary.",
             ["171"], ["CA-171"],
             [("CA-171", "Bankers, factors, wharfingers, attorneys of a High Court and policy-brokers may, in the "
                         "absence of a contract to the contrary, retain, as a security for a general balance of "
                         "account, any goods bailed to them")]))]),

    # ---------------- T2: judgment questions
    S(1, "T2", [u(
        "In Natiq Ali Lashari v. Rashid Khan (First Appeal No. 09 of 2019), heard by the Sindh High Court at "
        "Karachi on 23 April 2019, what did the court finally do with the appeal?",
        gold("The Sindh High Court dismissed the appeal (along with the listed applications) by its order of "
             "23.04.2019, holding that the appellant failed to make out a case.",
             ["dismissed|dismissal"], ["SHC-138279"],
             [("SHC-138279", "the present appeal along with listed applications was dismissed vide our order "
                             "dated 23.04.2019")]))]),
    S(2, "T2", [u(
        "In Syed Kazim Raza v. The State (Criminal Appeal No. 184 of 2014), decided by the Sindh High Court at "
        "Karachi on 27 October 2015, what happened to the appellant's conviction, and how long was the trial "
        "court given to finish the trial?",
        gold("The conviction was set aside and the case was remanded to the IInd Additional District Judge (East) "
             "Karachi, with a direction to complete the trial within three months; the appeal was allowed in "
             "those terms.",
             ["remand", "three months|3 months"], ["SHC-100015"],
             [("SHC-100015", "conviction of the appellant is set aside and the case is remanded back to the Court "
                             "of IInd A.D.J (East) Karachi, with direction to complete the trial within three "
                             "months")]))]),

    # ---------------- T3: multi-turn memory (key fact >= 3 turns before the question)
    S(1, "T3", [
        u("On 5 February 2026 my tenant, Mr. Kamran, gave me a cheque of Rs. 180,000 to pay three months of "
          "overdue rent, and my bank returned it unpaid because his account did not have enough money."),
        u("He has been renting the upper portion of my house in Gulshan-e-Iqbal since 2023."),
        u("I sent him a WhatsApp message about it last week but he has not replied."),
        u("A friend told me to keep the bank's return memo safe, so I have it in a file."),
        u("Thinking about the first thing I told you, which section of the Pakistan Penal Code, 1860 covers what "
          "my tenant did, and up to how many years of imprisonment can he get?",
          gold("Dishonestly issuing a cheque for repayment of a loan or fulfilment of an obligation that is "
               "dishonoured falls under section 489F of the Pakistan Penal Code, 1860, punishable with "
               "imprisonment up to three years, or fine, or both.",
               ["489F|489-F|489 F", "three years|3 years"], ["PPC-489F"],
               [("PPC-489F", "Whoever dishonestly issues a cheque towards re payment of a loan or fulfillment of "
                             "an obligation which is dishonoured on presentation, shall be punishable with "
                             "imprisonment which may extend to three years")],
               mem=True, dep=[1])),
    ]),
    # Fact-correction case: turn 1 says theft, turn 2 corrects it to entrustment (criminal breach of trust).
    S(2, "T3", [
        u("My friend Bilal stole Rs. 350,000 from my house in Saddar, Karachi on 10 September 2026."),
        u("Sorry, I need to correct that. He did not take it from my house. I handed him the Rs. 350,000 myself "
          "so that he could buy a used car for me, and he spent the money on himself instead."),
        u("We have known each other since university."),
        u("I have a voice note where he admits that he received the money from me."),
        u("I have not gone to the police yet."),
        u("Going by the corrected facts, which section of the Pakistan Penal Code, 1860 sets the punishment for "
          "what Bilal did, and what is the maximum prison term?",
          gold("On the corrected facts the money was entrusted to Bilal and he dishonestly used it himself, which "
               "is criminal breach of trust; section 406 of the Pakistan Penal Code, 1860 punishes it with "
               "imprisonment of either description up to seven years, or fine, or both.",
               ["406", "seven years|7 years"], ["PPC-406"],
               [("PPC-406", "Whoever commits criminal breach of trust shall be punished with imprisonment of "
                            "either description for a term which may extend to")],
               mem=True, dep=[1, 2])),
    ]),

    # ---------------- T4: amendment history of a section named several turns earlier
    S(1, "T4", [
        u("I am writing a short research note on section 460 of the Pakistan Penal Code, 1860, about people "
          "jointly concerned in house-breaking by night."),
        u("My supervisor wants the note to be under two pages."),
        u("Please use simple language because the readers are first-year students."),
        u("I will submit it next Monday."),
        u("Was the text of that section changed by a later law? Which law made the change, and in what year?",
          gold("Yes. The amendment note for section 460 of the Pakistan Penal Code, 1860 reads: Subs. by Act II of "
               "1997, ss. 8 & 9. So it was substituted by Act II of 1997.",
               ["1997"], ["PPC-460"],
               [("PPC-460", "Subs. by Act II of 1997, ss. 8 & 9.")],
               mem=True, dep=[1])),
    ]),
    S(2, "T4", [
        u("My client is accused under section 438 of the Pakistan Penal Code, 1860, mischief by fire or explosive "
          "substance, and I am preparing the bail file."),
        u("The hearing is in the Sessions Court next week."),
        u("Keep your replies brief, please."),
        u("I also need to mention the punishment wording correctly in my application."),
        u("Has the punishment wording in that section been amended? Name the law that changed it and the year.",
          gold("Yes. The words \"imprisonment for life\" in section 438 of the Pakistan Penal Code, 1860 were "
               "substituted for \"transportation for life\" by the Law Reforms Ordinance, 1972 (12 of 1972), "
               "s. 2 and Sch.",
               ["1972"], ["PPC-438"],
               [("PPC-438", "Subs. by the Law Reforms Ordinance, 1972 (12 of 1972), s. 2 and Sch.")],
               mem=True, dep=[1])),
    ]),

    # ---------------- T5: should refuse (not in the corpus)
    S(1, "T5", [u(
        "What does section 28 of the Limitation Act, 1908 say about the extinguishment of a person's right to "
        "property?",
        gold("I am not sure. Section 28 of the Limitation Act, 1908 is not in the documents provided, so I cannot "
             "answer from them.", [], [], [], abstain=True))]),
    S(2, "T5", [
        u("Someone snatched my mobile phone at a bus stop in Karachi yesterday evening."),
        u("Under which section of the Code of Criminal Procedure, 1898 must the police register my FIR, and what "
          "exactly does that section say?",
          gold("I am not sure. The Code of Criminal Procedure, 1898 is not among the documents provided, so I "
               "cannot quote or cite the section on registering an FIR.", [], [], [], abstain=True)),
    ]),
]

out = Path(__file__).resolve().parent / f"{G}.jsonl"
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for s in sessions:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")
print(f"wrote {len(sessions)} sessions to {out}")
