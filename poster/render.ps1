param([string]$Pptx, [string]$Png, [int]$Width = 2400)
$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open((Resolve-Path $Pptx).Path, $true, $false, $false)
$h = [int]($Width * $pres.PageSetup.SlideHeight / $pres.PageSetup.SlideWidth)
$pres.Slides(1).Export($Png, "PNG", $Width, $h)
$pres.Close()
$app.Quit()
Write-Output "exported $Png"
