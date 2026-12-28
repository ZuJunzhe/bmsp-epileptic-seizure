How to rebuild the cover PDFs (Word is required):

1. Edit the course title / report type / extra lines in build_cover.py if needed.
2. Run:  py -3.11 build_cover.py
   This creates two files from cover_template.docx:
     - cover_final.docx      -> Course Report cover       -> exported as cover.pdf
     - cover_code_final.docx -> Code Documentation cover  -> exported as cover_code.pdf
3. Export both DOCX files to PDF with Word (COM, works in PowerShell):

   $d = "full\path\to\report\cover"
   $word = New-Object -ComObject Word.Application
   $word.Visible = $false
   foreach ($n in @("cover_final","cover_code_final")) {
       $doc = $word.Documents.Open("$d\$n.docx", $false, $true)
       $out = "$d\" + ($n -replace "_final$","") + ".pdf"
       $doc.SaveAs($out, 17)            # 17 = wdFormatPDF
       $doc.Close($false)
   }
   $word.Quit()

The original template (封面.docx) is kept untouched as cover_template.docx.