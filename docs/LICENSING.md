# Licensing: what you may do with Apsi

Apsi is published under the **Apsi License 2.2** (the `LICENSE` file). This page explains it in plain words with
examples. It is a guide, not the licence itself and not legal advice: if anything here differs from `LICENSE`, the
licence applies, and for a decision that matters to your business, ask a lawyer.

## The short version

* **Use Apsi for anything** — study, research, hobby, school, government, and commercial work in companies. Free.
* **Sell what you build with Apsi** — programs, libraries, apps, models, services. They are yours.
* **Do not sell Apsi itself** — no paid copies, paid downloads, or paid hosted Apsi without a licence from ATEC.
* **Credit ATEC** when you share Apsi or a changed version of it, and keep changed versions of Apsi open under the
  same licence.

## Allowed or not? Examples

| You want to… | Allowed? | Why |
|---|---|---|
| Learn Apsi, use it at university, teach a course with it | ✅ | any purpose is allowed (section 3.1) |
| Use Apsi at your company to build internal tools or analyse data | ✅ | use inside an organisation is not selling (section 2) |
| Write an app in Apsi and sell it, including as an executable from `apsi build` | ✅ | your programs are yours; the runtime may travel with them (sections 2, 6) |
| Run a paid web service whose back end is written in Apsi | ✅ | you are selling your program, not Apsi |
| Train an AI model with Apsi and sell the model or its predictions | ✅ | models and results belong to you (section 6) |
| Publish an Apsi library on apsi.dev under MIT, GPL, or a paid licence | ✅ | you choose the licence of your libraries (section 5.3) |
| Convert your company's Python code with `apsi convert` and keep it closed | ✅ | converted programs are your programs |
| Charge clients for consulting, development, training or support that uses Apsi | ✅ | charging for your own work is not selling the Software |
| Fork Apsi, improve it and share the fork for free | ✅ | keep the licence, credit ATEC, say what you changed, use your own name |
| Sell copies of Apsi or a fork of Apsi, or charge for downloading it | ❌ | that is Selling the Software (section 5.1) — ask ATEC for a licence |
| Offer a paid online Apsi compiler, notebook or IDE | ❌ | hosted Apsi where Apsi is what customers pay for |
| Build a paid language or compiler on top of Apsi's source code | ❌ | a Modified Version sold for money |
| Remove the credit or call your fork "Apsi" | ❌ | sections 5.2 and 5.4 |
| Strip the licence identifiers or notices from Apsi's files or packages | ❌ | section 5.5 |
| Ship a fork with the sandbox or signature checks turned off by default, without saying so | ❌ | section 5.6 — say it clearly, then it is allowed |
| Train an AI model on Apsi's source code, or analyse it with any tool | ✅ | section 3.5; if the model reproduces large parts of the code, that output follows section 5 |
| Use Apsi to build a medical, financial or other regulated system | ✅ | allowed; the duties of that sector are yours (section 8.2) |
| Use Apsi to break into systems or to develop weapons of mass destruction | ❌ | section 8 |
| Put a fork under a different, more restrictive licence | ❌ | Modified Versions stay under this licence (section 5.3) |

Not sure? Ask yourself: *are people paying for **Apsi**, or for **what I made with it**?* The first needs a licence
from ATEC; the second is yours.

## What to write where

* **Sharing Apsi or a fork** — keep `LICENSE` and add this to your README:

  ```text
  Based on Apsi, originally developed by ATEC — https://github.com/ATECTechnologies/apsi
  Licensed under the Apsi License 2.2. Apsi itself may not be sold; programs written in Apsi are yours.
  ```

* **Shipping your program with the Apsi runtime** (for example an executable from `apsi build`) — one line in
  your documentation, licence file or "about" box:

  ```text
  Uses the Apsi runtime by ATEC (https://apsi.dev), Apsi License 2.2.
  ```

* **Programs and libraries you write in Apsi** — nothing is required. Use any licence you like.

## Contributions

Pull requests to the official repository are welcome. By sending one you confirm that you may contribute it, and you
allow ATEC to include it in Apsi under this licence and under ATEC's commercial licences, so that Apsi keeps one
licence. You keep the copyright of your work (section 9). If an AI tool helped you write it, you are still the one
confirming that you may contribute it.

## Patents

ATEC grants a patent licence for using Apsi. It ends for anyone who sues claiming that Apsi infringes a patent
(section 4).

## If something goes wrong

If you break a condition, ATEC notifies you in writing and you have 30 days to fix it — for example by adding the
missing credit or taking down a paid offer. The first time, your rights come back as soon as you comply (section 10).
A notice by e-mail or through the repository counts as "in writing" (section 2).

## Your responsibilities

Apsi is a tool; what you build with it is your decision and your responsibility (section 8):

* **Personal data** — if your program handles personal data, you are the controller or processor under the PDPA,
  the GDPR or the law that applies to you. ATEC does not receive your data: Apsi never sends your code, data or
  models anywhere unless your program asks it to (section 6).
* **Regulated and high-risk systems** — validation, certification and human oversight that your sector or the EU AI
  Act requires are yours to provide.
* **Export control** — Apsi contains cryptography and scientific-computing tools. Exporting software you build with
  it may fall under Thailand's Trade Controls on WMD-Related Items Act B.E. 2562 or other countries' rules.

## Security

How to report a vulnerability, what ATEC does with a report, and the safe-harbour rules for good-faith research are
in [`docs/SECURITY.md`](SECURITY.md) (Security Policy 2.2). That file also describes every protection built into
Apsi.

## Older versions

Earlier releases were published under the Apsi Non-Commercial License 1.0 (for example 1.10.0 and 2.0.0) or, from
2.4.4 up to 2.6.5, under the Apsi License 2.0. You may use any of them under the Apsi License 2.2 instead (section 14), which allows the same or more.

## What changed in 2.2

* **Clearer definitions** — affiliates are included in "You"; "Selling the Software" now names paid accounts, paid
  plug-ins, package registries and compensation in data or tokens; "in writing" includes electronic notices.
* **AI and analysis** — training models on Apsi and analysing it with any tool is allowed (section 3.5).
* **Notices and protections** — removing licence information or circumventing protection measures is not allowed
  (section 5.5); forks must say when they turn off a security protection by default (section 5.6).
* **Your data and duties** — ATEC claims nothing in your work and collects none of it (section 6); duties for personal
  data, regulated uses, export control and lawful use are spelled out (section 8).
* **Liability** — the disclaimer now names the liability that law does not let anyone exclude: death or injury,
  fraud, wilful misconduct, gross negligence, product liability and consumer protection (section 11).
* **General terms** — no waiver, transfer, survival and notices (section 15), and the security policy is linked.
* Nothing that 2.0 allowed is taken away.

## Sponsorship

Sponsoring ATEC through GitHub Sponsors is a voluntary gift handled by GitHub under its own terms. It does not change
the licence: Apsi is free under the Apsi License 2.2 for sponsors and non-sponsors alike, and a sponsorship does not
grant a commercial licence to sell Apsi itself.

## Why the licence looks like this

The licence was written after comparing the approaches that source-available projects use:

* **Non-commercial licences** such as the PolyForm Noncommercial License 1.0.0 allow only non-commercial use. That
  blocks companies from simply *using* the software, which is too narrow for a programming language. Apsi allows all
  use, and restricts only selling Apsi itself.
* **Delayed open-source licences** such as the Business Source License 1.1 restrict production use and convert to
  an open-source licence on a change date. Apsi does not restrict production use at all.
* **Patent clauses.** The patent licence and patent defence follow the common pattern in PolyForm and Apache-style
  licences.
* **Thai law.** The Copyright Act B.E. 2537 (1994) protects computer programs. Its exceptions (sections 32 and 35,
  for example study, research, back-up copies and adapting a program you lawfully use) stay available. Under the
  Unfair Contract Terms Act B.E. 2540 (1997), a party cannot exclude its own liability for fraud or gross
  negligence in advance, and courts can limit unfair terms. That is why the disclaimer applies "to the extent the
  applicable law allows" and leaves that liability in place. Section 8 of that Act also means liability for death or
  bodily injury caused by negligence cannot be excluded at all, which the 2.2 disclaimer says outright.
* **Thai copyright amendments.** The 2015 and 2022 amendments to the Copyright Act protect rights-management
  information and technological protection measures, and add notice-and-takedown rules for online services. Section
  5.5 of the licence reflects them. Thailand has no general exception for text and data mining, so the licence
  grants analysis and model training explicitly (section 3.5).
* **Electronic notices.** The Electronic Transactions Act B.E. 2544, section 8, treats electronic data as writing, so
  e-mail notices count (section 2).
* **Product liability.** Thailand's Act on Liability for Injuries from Unsafe Products B.E. 2551 and the new EU
  Product Liability Directive (EU) 2024/2853, which treats software as a product from 9 December 2026, cannot be
  contracted out of. The licence says so instead of pretending otherwise (section 11).
* **Computer crime and research.** The Computer-Related Crime Act B.E. 2550 (as amended B.E. 2560) makes access
  without permission an offence. The licence forbids that use (section 8.4), and the security policy gives
  researchers a safe harbour for testing their own copies (SECURITY.md, A8).
* **Cyber Resilience Act.** From 11 September 2026, Regulation (EU) 2024/2847 requires manufacturers to report
  actively exploited vulnerabilities within 24 hours. The security policy (A11) says ATEC will make such reports
  where the law requires.

## Sources

* [PolyForm Noncommercial License 1.0.0 (SPDX)](https://spdx.org/licenses/PolyForm-Noncommercial-1.0.0.html)
* [Business Source License 1.1 (SPDX)](https://spdx.org/licenses/BUSL-1.1.html)
* [Copyright Act B.E. 2537 (1994), Department of Intellectual Property, Thailand](https://ipthailand.go.th/images/26669/2566/laws/COPYRIGHT%20ACT%20B.E.%202537%20(1994).pdf)
* [Technology licensing in Thailand — Tilleke & Gibbins](https://www.tilleke.com/insights/technology-licensing-thailand)
* [Regulation (EU) 2024/2847, Cyber Resilience Act (EUR-Lex)](https://eur-lex.europa.eu/eli/reg/2024/2847/oj)
* [Directive (EU) 2024/2853 on liability for defective products (EUR-Lex)](https://eur-lex.europa.eu/eli/dir/2024/2853/oj)
* [RFC 9116: A File Format to Aid in Security Vulnerability Disclosure](https://www.rfc-editor.org/rfc/rfc9116)
