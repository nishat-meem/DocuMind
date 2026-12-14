"""Build the sample policy PDFs in data/samples.

The company and all content are made up. Some things are there on purpose
so we have something to test retrieval against later:
- the handbook and IT policy disagree on reporting lost devices (48h vs 1h)
- the handbook and travel policy disagree on the expense deadline (60 vs 30 days)
- "password" appears in the travel policy in an unrelated context
- salary, pension, company cars and dress code aren't covered anywhere

Each page is laid out on its own so we know which page every fact is on.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe -m scripts.generate_sample_pdfs
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

from src.config import settings

COMPANY = "Brightlake Solutions GmbH"
FIXED_PDF_DATE = "D:20260101000000Z"
PAGE_RECT = pymupdf.paper_rect("a4")  # 595 x 842 pt
BODY_RECT = pymupdf.Rect(60, 80, PAGE_RECT.width - 60, PAGE_RECT.height - 70)

CSS = """
body { font-family: sans-serif; font-size: 10.5pt; line-height: 1.35; }
h1 { font-size: 17pt; margin-bottom: 4pt; }
h2 { font-size: 12.5pt; margin-top: 10pt; margin-bottom: 3pt; }
h3 { font-size: 11pt; margin-top: 6pt; margin-bottom: 2pt; }
p, li { margin-top: 0; margin-bottom: 5pt; }
"""

# one HTML string per page

EMPLOYEE_HANDBOOK = {
    "filename": "employee_handbook.pdf",
    "title": "Employee Handbook",
    "version": "Version 3.2 - effective 1 January 2026",
    "pages": [
        # p1: intro, working hours, overtime
        """
<h1>Employee Handbook</h1>
<p><i>Version 3.2 - effective 1 January 2026. Owner: Human Resources.</i></p>

<h2>1. Introduction and Scope</h2>
<p>This handbook describes the employment conditions and everyday working rules
at Brightlake Solutions GmbH. It applies to all permanent and fixed-term
employees in Germany. Interns and external contractors are covered only where
their contract says so. Where this handbook and an individual employment
contract differ, the employment contract takes precedence.</p>
<p>Related policies: the IT Security Policy governs the use of company devices
and systems, and the Company Travel Policy governs business trips.</p>

<h2>2. Working Hours</h2>
<h3>2.1 Standard working time</h3>
<p>The standard working time for full-time employees is 40 hours per week,
Monday to Friday. Part-time working hours are set out in the individual
employment contract.</p>
<h3>2.2 Flexitime and core hours</h3>
<p>Employees may start and finish work flexibly between 07:00 and 20:00.
Core hours are 10:00 to 15:00 (Friday: 10:00 to 13:00); during core hours
employees are expected to be available unless they are on approved leave.
Working time is recorded in the HR portal on a daily basis.</p>
<h3>2.3 Breaks</h3>
<p>Employees must take a break of at least 30 minutes when working more than
six hours, and at least 45 minutes when working more than nine hours.
Breaks are not counted as working time.</p>
<h3>2.4 Overtime</h3>
<p>Overtime must be approved in advance by the line manager. Approved overtime
is compensated by time off in lieu, which must be taken within three months.
Overtime is paid out only in exceptional cases agreed with Human Resources.
Daily working time must not exceed ten hours.</p>
""",
        # p2: leave
        """
<h2>3. Leave and Absence</h2>
<h3>3.1 Annual leave</h3>
<p>Full-time employees are entitled to 28 working days of paid annual leave
per calendar year. Part-time employees receive leave on a pro-rata basis
according to their number of working days per week. In the year of joining
or leaving, the entitlement is calculated pro rata for each full month of
employment.</p>
<h3>3.2 Requesting leave</h3>
<p>Leave is requested through the HR portal and approved by the line manager.
Requests for more than three consecutive working days must be submitted at
least two weeks in advance. During the probation period, leave may be taken
after consultation with the line manager.</p>
<h3>3.3 Carry-over</h3>
<p>Up to five days of unused annual leave may be carried over into the next
calendar year. Carried-over days must be taken by 31 March; days not taken by
then expire unless operational reasons prevented the employee from taking
them.</p>
<h3>3.4 Sickness absence</h3>
<p>Employees who are unable to work due to illness must inform their line
manager before 10:00 on the first day of absence. A medical certificate
(electronic certificate of incapacity for work) is required from the third
calendar day of absence. The line manager may request a certificate from the
first day in justified cases.</p>
<h3>3.5 Special leave</h3>
<p>Paid special leave is granted for the following occasions: own wedding
(1 day), birth of a child (2 days), death of a close family member (2 days)
and relocation for business reasons (1 day). Parental leave and other
statutory leave follow German law.</p>
""",
        # p3: remote work, equipment, expenses, contacts
        """
<h2>4. Remote Working</h2>
<h3>4.1 Eligibility and scope</h3>
<p>After completing the six-month probation period, employees may work
remotely for up to two days per week, subject to approval by their line
manager. Remote days are agreed within the team and entered in the team
calendar. Working remotely for three or more days per week requires
approval by Human Resources and a written remote-work agreement.</p>
<h3>4.2 Working from abroad</h3>
<p>Remote work from outside Germany is limited to 20 working days per
calendar year and requires prior approval by Human Resources, because of tax
and social-security implications.</p>
<h3>4.3 Equipment</h3>
<p>Remote work must be carried out on a company laptop. Employees must follow
the IT Security Policy when working remotely. Lost or stolen company equipment
must be reported to the line manager within 48 hours.</p>

<h2>5. Expenses</h2>
<p>Work-related expenses, including travel expenses, must be submitted for
reimbursement within 60 days of being incurred. Details on travel costs are
set out in the Company Travel Policy.</p>

<h2>6. Contacts</h2>
<p>Questions about this handbook: Human Resources, hr@brightlake.example.
Questions about working time recording: the HR portal help page.</p>
""",
    ],
}

IT_SECURITY_POLICY = {
    "filename": "it_security_policy.pdf",
    "title": "IT Security Policy",
    "version": "Version 2.0 - effective 1 March 2026",
    "pages": [
        # p1: scope, passwords, MFA
        """
<h1>IT Security Policy</h1>
<p><i>Version 2.0 - effective 1 March 2026. Owner: Information Security Team.</i></p>

<h2>1. Purpose and Scope</h2>
<p>This policy protects the confidentiality, integrity and availability of
information at Brightlake Solutions GmbH. It applies to all employees,
contractors and interns who use company devices, accounts or data,
whether in the office, at home or while travelling.</p>

<h2>2. Passwords and Authentication</h2>
<h3>2.1 Password requirements</h3>
<p>Passwords must be at least 14 characters long. Passphrases made of several
unrelated words are recommended. The last ten passwords may not be reused.
Passwords must not contain the user's name or the company name.</p>
<h3>2.2 Password changes</h3>
<p>Passwords do not expire on a fixed schedule. A password must be changed
immediately if there is any suspicion that it has been disclosed or
compromised.</p>
<h3>2.3 Multi-factor authentication</h3>
<p>Multi-factor authentication (MFA) is mandatory for email, the VPN and all
cloud services. The approved second factor is the company authenticator app.
SMS codes may be used only as a temporary fallback.</p>
<h3>2.4 Password managers and sharing</h3>
<p>The approved password manager is KeyVault. Passwords must never be shared
with anyone, including colleagues and IT staff. The IT Service Desk will never
ask for a password.</p>
""",
        # p2: access control, data classification
        """
<h2>3. Access Control</h2>
<h3>3.1 Least privilege</h3>
<p>Access to systems and data is granted on a need-to-know basis and limited to
what is required for the employee's role.</p>
<h3>3.2 Requesting access</h3>
<p>Access is requested through a ticket at the IT Service Desk and must be
approved by the employee's line manager. Access to Confidential or Strictly
Confidential data additionally requires approval by the data owner.</p>
<h3>3.3 Access reviews</h3>
<p>Data owners review access rights every quarter. Access that is no longer
required is removed within five working days of the review.</p>
<h3>3.4 Administrator and shared accounts</h3>
<p>Administrator rights are assigned through a separate administrator account
that is used only for administrative tasks. Shared or group accounts are not
permitted.</p>
<h3>3.5 Joiners, movers and leavers</h3>
<p>When an employee changes role, access that is no longer needed is removed.
When an employee leaves the company, all accounts are disabled at the end of
the last working day.</p>

<h2>4. Data Classification</h2>
<p>Information is classified into four levels: Public, Internal, Confidential
and Strictly Confidential. Confidential and Strictly Confidential information
must not be stored on personal devices or on USB storage media. Strictly
Confidential information may be sent outside the company only in encrypted
form.</p>
""",
        # p3: devices, remote/travel security, incidents
        """
<h2>5. Device Security</h2>
<p>All company laptops use full-disk encryption (BitLocker). Screens lock
automatically after five minutes of inactivity; employees must lock their
screen whenever they leave their workstation. Security updates must be
installed within 14 days of release. Never leave devices unattended in
public places such as trains, cafes or airports.</p>
<p>Personal devices may be used only for email and calendar access, and only
through the approved mobile device management (MDM) app.</p>

<h2>6. Remote Working and Travel</h2>
<p>When accessing internal systems from outside the office, employees must
connect through the company VPN. Public Wi-Fi networks may be used only with
the VPN active. When working in public spaces, a privacy screen filter must be
used. On flights, laptops must be carried in hand luggage and never checked
in.</p>

<h2>7. Incident Reporting</h2>
<p>Lost or stolen devices must be reported to the IT Service Desk immediately,
and in any case within one hour of discovery, so that the device can be locked
and wiped remotely. The IT Service Desk is available 24/7 on internal
extension 4444.</p>
<p>Suspected phishing emails must be reported using the "Report Phishing"
button in the email client. Other suspected security incidents must be
reported to the Information Security Team at security@brightlake.example.</p>
""",
    ],
}

TRAVEL_POLICY = {
    "filename": "travel_policy.pdf",
    "title": "Company Travel Policy",
    "version": "Version 1.4 - effective 1 February 2026",
    "pages": [
        # p1: approval, booking, transport
        """
<h1>Company Travel Policy</h1>
<p><i>Version 1.4 - effective 1 February 2026. Owner: Finance Department.</i></p>

<h2>1. Scope</h2>
<p>This policy applies to all business trips by employees of Brightlake
Solutions GmbH. It covers approval, booking, transport, accommodation, meals
and the reimbursement of travel expenses.</p>

<h2>2. Approval and Booking</h2>
<p>Every business trip requires prior approval by the line manager. Trips
outside Germany additionally require approval by the head of department.</p>
<p>Travel is booked through the company travel portal TripDesk, at least
14 days in advance where possible. If you have forgotten your TripDesk
password, contact the Travel Desk to have it reset.</p>

<h2>3. Transport</h2>
<h3>3.1 Rail</h3>
<p>Rail is the preferred means of transport for journeys under 500 km.
Second-class tickets are standard; first class is permitted for train
journeys lasting more than four hours.</p>
<h3>3.2 Air travel</h3>
<p>Flights are booked in economy class. Business class is permitted only for
flights of more than eight hours and requires approval by the head of
department.</p>
<h3>3.3 Private car, taxis and rental cars</h3>
<p>Use of a private car for business travel is reimbursed at EUR 0.30 per
kilometre. Taxis may be used when no reasonable public transport is available
or for journeys after 22:00. Rental cars must be booked in the compact
category through TripDesk.</p>
""",
        # p2: accommodation, meals
        """
<h2>4. Accommodation</h2>
<p>Hotels are booked through TripDesk. The maximum room rate in Germany is
EUR 150 per night including breakfast. In Munich, Frankfurt and Hamburg the
maximum is EUR 180 per night. For trips abroad, the country-specific
accommodation rates published by the German Federal Ministry of Finance
apply.</p>
<p>Minibar items, pay-TV and other personal costs are not reimbursed.
Higher rates are accepted only if no cheaper hotel was available, and the
reason must be documented with the booking.</p>

<h2>5. Meals and Per Diem Allowances</h2>
<h3>5.1 Domestic trips</h3>
<p>For business trips within Germany, a per diem meal allowance is paid:
EUR 14 for an absence of more than eight hours on a single day, and EUR 28 for
each full day (24 hours) of absence. Arrival and departure days of
multi-day trips count as EUR 14 each.</p>
<h3>5.2 Meals provided</h3>
<p>If meals are provided free of charge (for example by a hotel, a customer or
at a conference), the allowance is reduced: by 20 percent of the full-day rate
for breakfast and by 40 percent for each lunch or dinner.</p>
<h3>5.3 Trips abroad</h3>
<p>For trips abroad, the country-specific per diem rates of the German Federal
Ministry of Finance apply.</p>
<h3>5.4 Alcohol and client entertainment</h3>
<p>Alcoholic drinks are not reimbursed, except as part of approved client
entertainment. Client entertainment must be approved in advance by the
line manager and documented with the names of all participants.</p>
""",
        # p3: expense claims, insurance, devices, contacts
        """
<h2>6. Expense Claims and Reimbursement</h2>
<p>Travel expenses must be claimed through TripDesk within 30 days after the
end of the trip. Original receipts are required for every expense above
EUR 10. Approved claims are reimbursed with the next monthly payroll.
Claims submitted more than 90 days after the end of the trip are rejected.</p>

<h2>7. Health, Safety and Insurance</h2>
<p>All employees on business trips are covered by the company's travel health
insurance. Before travelling abroad, employees must check the travel advice of
the German Federal Foreign Office. In an emergency during a trip, contact the
24-hour travel assistance line listed in TripDesk.</p>

<h2>8. Company Devices While Travelling</h2>
<p>Company laptops and phones taken on business trips are subject to the IT
Security Policy. In particular, connect only through the company VPN and do
not leave devices in parked cars or hotel rooms without a safe.</p>

<h2>9. Contacts</h2>
<p>Travel Desk: travel@brightlake.example. Questions about expense claims:
Finance Department, finance@brightlake.example.</p>
""",
    ],
}

DOCUMENTS = [EMPLOYEE_HANDBOOK, IT_SECURITY_POLICY, TRAVEL_POLICY]


def build_pdf(spec: dict, out_dir: Path) -> Path:
    """Write one document to out_dir and return its path."""
    doc = pymupdf.open()
    total = len(spec["pages"])
    for number, html in enumerate(spec["pages"], start=1):
        page = doc.new_page(width=PAGE_RECT.width, height=PAGE_RECT.height)
        page.insert_text((60, 50), f"{COMPANY} - {spec['title']}", fontsize=8, color=(0.4, 0.4, 0.4))
        # scale_low=1 stops PyMuPDF from shrinking text to make it fit
        spare_height, _ = page.insert_htmlbox(BODY_RECT, html, css=CSS, scale_low=1)
        if spare_height < 0:
            raise RuntimeError(f"{spec['filename']} page {number}: content does not fit")
        page.insert_text(
            (60, PAGE_RECT.height - 40),
            f"Synthetic demonstration document - {spec['version']} - Page {number} of {total}",
            fontsize=8,
            color=(0.4, 0.4, 0.4),
        )
    # fixed dates + no_new_id so every run produces the same bytes (and doc_ids)
    doc.set_metadata(
        {
            "title": spec["title"],
            "author": COMPANY,
            "subject": "Synthetic demonstration document",
            "creationDate": FIXED_PDF_DATE,
            "modDate": FIXED_PDF_DATE,
        }
    )
    out_path = out_dir / spec["filename"]
    doc.save(out_path, garbage=3, deflate=True, no_new_id=True)
    doc.close()
    return out_path


def main() -> int:
    out_dir = settings.sample_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Generating synthetic corpus in {out_dir}")
    for spec in DOCUMENTS:
        path = build_pdf(spec, out_dir)
        print(f"  [OK] {path.name:<26} {len(spec['pages'])} pages  {path.stat().st_size:>7,} bytes")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
